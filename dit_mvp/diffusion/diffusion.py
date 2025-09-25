import torch
import torch.nn.functional as F

from .schedulers import get_beta_schedule


class DiffusionProcess:
    """扩散过程管理类."""

    def __init__(self, timesteps=1000, beta_schedule="linear", objective="pred_noise"):
        self.timesteps = timesteps
        self.objective = objective

        # 获取beta调度
        self.betas = get_beta_schedule(beta_schedule, timesteps)

        # 预计算扩散参数
        alphas = 1.0 - self.betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])

        # 计算前向过程参数
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        # 计算后向过程参数
        self.posterior_variance = self.betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        # 确保方差非负
        self.posterior_variance = torch.clamp(self.posterior_variance, min=1e-20)

        # 对数方差裁剪
        self.logvar = torch.log(self.posterior_variance)

        # 预计算系数
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)

        # 后验均值系数
        self.posterior_mean_coef1 = self.betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        # 缓存参数到CPU，使用时再移动到对应设备
        self._cache_params_to_cpu()

    def _cache_params_to_cpu(self):
        """将参数缓存到CPU，避免GPU内存占用."""
        self.cached_params = {
            "betas": self.betas,
            "sqrt_alphas_cumprod": self.sqrt_alphas_cumprod,
            "sqrt_one_minus_alphas_cumprod": self.sqrt_one_minus_alphas_cumprod,
            "posterior_variance": self.posterior_variance,
            "sqrt_recip_alphas_cumprod": self.sqrt_recip_alphas_cumprod,
            "posterior_mean_coef1": self.posterior_mean_coef1,
            "posterior_mean_coef2": self.posterior_mean_coef2,
        }

    def q_sample(self, x_start, t, noise=None):
        """前向扩散过程：根据x_0和t计算x_t."""
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """计算后验分布的均值和方差."""
        posterior_mean = (
            self.extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self.extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self.extract(self.posterior_variance, t, x_t.shape)
        return posterior_mean, posterior_variance

    def p_losses(self, denoise_fn, x_start, t, y=None, noise=None, loss_type="l2", weights=None):
        """计算扩散模型的损失."""
        if noise is None:
            noise = torch.randn_like(x_start)

        x_t = self.q_sample(x_start=x_start, t=t, noise=noise)

        predicted = denoise_fn(x_t, t, y) if y is not None else denoise_fn(x_t, t)

        if self.objective == "pred_noise":
            # 预测噪声
            target = noise
        elif self.objective == "pred_x0":
            # 预测原始图像
            target = x_start
        else:
            raise ValueError(f"Unknown objective: {self.objective}")

        if loss_type == "l1":
            loss = F.l1_loss(predicted, target, reduction="none")
        elif loss_type == "l2":
            loss = F.mse_loss(predicted, target, reduction="none")
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(predicted, target, reduction="none")
        else:
            raise NotImplementedError(f"Unsupported loss type: {loss_type}")

        # 计算每个元素的损失
        loss = loss.mean(dim=list(range(1, len(loss.shape))))

        # 应用权重（如果有）
        if weights is not None:
            loss = loss * weights

        return loss.mean()

    @torch.no_grad()
    def p_sample(self, denoise_fn, x, t, t_index, y=None, clip_denoised=True):
        """从p(x_{t-1} | x_t)采样."""
        betas_t = self.extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_cumprod_t = self.extract(self.sqrt_recip_alphas_cumprod, t, x.shape)

        # 方程11：预测x_0
        pred_noise = denoise_fn(x, t, y) if y is not None else denoise_fn(x, t)

        pred_x0 = sqrt_recip_alphas_cumprod_t * (x - betas_t * pred_noise / sqrt_one_minus_alphas_cumprod_t)

        if clip_denoised:
            pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

        if t_index == 0:
            return pred_x0
        else:
            # 计算后验均值和方差
            posterior_mean, posterior_variance = self.q_posterior_mean_variance(pred_x0, x, t)

            # 确保方差非负
            posterior_variance = torch.clamp(posterior_variance, min=1e-20)

            noise = torch.randn_like(x)
            # 方程12：从后验分布采样
            return posterior_mean + torch.sqrt(posterior_variance) * noise

    @torch.no_grad()
    def p_sample_loop(
        self,
        denoise_fn,
        shape,
        y=None,
        device="cuda",
        clip_denoised=True,
        progress_callback=None,
    ):
        """从x_T开始逐步采样."""
        batch_size = shape[0]
        # 从噪声开始
        img = torch.randn(shape, device=device)

        # 类别生成
        if y is not None and not isinstance(y, torch.Tensor):
            if isinstance(y, int):
                y = torch.full((batch_size,), y, device=device, dtype=torch.long)
            else:
                y = torch.tensor(y, device=device, dtype=torch.long)
                if y.shape[0] != batch_size:
                    raise ValueError(f"Label tensor size {y.shape[0]} does not match batch size {batch_size}")
        elif y is not None:
            y = y.to(device)

        imgs = []
        for i, step in enumerate(reversed(range(0, self.timesteps))):
            t = torch.full((batch_size,), step, device=device, dtype=torch.long)
            img = self.p_sample(denoise_fn, img, t, step, y=y, clip_denoised=clip_denoised)

            if progress_callback is not None:
                progress_callback(i + 1, self.timesteps)

            if step % max(1, self.timesteps // 10) == 0:  # 保存10个时间步的结果
                imgs.append(img.cpu())

        return imgs

    @torch.no_grad()
    def sample(
        self,
        denoise_fn,
        image_size,
        batch_size=16,
        channels=3,
        y=None,
        device="cuda",
        clip_denoised=True,
        progress_callback=None,
    ):
        """生成样本."""
        return self.p_sample_loop(
            denoise_fn,
            (batch_size, channels, image_size, image_size),
            y,
            device,
            clip_denoised=clip_denoised,
            progress_callback=progress_callback,
        )

    def extract(self, a, t, x_shape):
        """从a中提取t对应的系数，优化设备处理."""
        batch_size = t.shape[0]
        # 将参数移动到t所在的设备
        if a.device != t.device:
            a = a.to(t.device)
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    # 添加一些实用方法
    def get_alpha_cumprod(self, t, shape=None):
        """获取alpha累积乘积."""
        if shape is None:
            return self.sqrt_alphas_cumprod[t] if t.dim() == 0 else self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        return self.extract(self.sqrt_alphas_cumprod, t, shape)

    def get_snr(self, t):
        """获取信噪比(SNR)."""
        alphas_cumprod = self.sqrt_alphas_cumprod**2
        return alphas_cumprod[t] / (1 - alphas_cumprod[t])

    def add_noise(self, x_start, t, noise=None):
        """添加噪声的便捷方法."""
        return self.q_sample(x_start, t, noise)
