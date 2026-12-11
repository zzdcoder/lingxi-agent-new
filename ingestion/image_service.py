"""
图片归一化服务（设计文档 §42）

职责：校验 → 解码 → 去 EXIF → 缩边 → 重编码 → 内容哈希。
服务端必须再处理一次，不信任前端压缩结果。

输入只接受配置允许的格式，输出统一为 JPEG（有损、体积可控、模型兼容性好）。
这一步同时去掉了 EXIF：重新编码不会携带原图的元数据，避免 GPS / 设备信息外发。
"""

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from core.config import settings
from core.exceptions import FileUploadException

# 输出统一 JPEG；配置里的类型白名单只管输入
OUTPUT_CONTENT_TYPE = "image/jpeg"


@dataclass
class NormalizedImage:
    """归一化结果。data 为可直接入库 / 上传的最终字节。"""

    data: bytes
    width: int
    height: int
    content_type: str
    content_hash: str
    quality: int


def allowed_image_types() -> list[str]:
    """解析配置的图片类型白名单。"""
    return [
        t.strip().lower()
        for t in (settings.image_allowed_types or "").split(",")
        if t.strip()
    ]


def normalize_image(data: bytes, declared_content_type: str | None) -> NormalizedImage:
    """
    归一化一张图片。

    :param data: 原始字节
    :param declared_content_type: 客户端声明的 MIME（仅用于前置提示，真实格式以解码为准）
    :raises FileUploadException: 格式不允许、超限、解码失败
    """
    if not settings.image_enabled:
        raise FileUploadException("图片输入未开启，请联系管理员开启 image_enabled")

    declared = (declared_content_type or "").lower()
    allowed = allowed_image_types()
    if allowed and declared not in allowed:
        raise FileUploadException(f"不支持的图片类型：{declared or '未知'}，仅支持 {', '.join(allowed)}")

    max_bytes = int(settings.image_max_size_mb) * 1024 * 1024
    if max_bytes > 0 and len(data) > max_bytes:
        raise FileUploadException(
            f"图片超过大小上限：{len(data) / 1024 / 1024:.1f}MB > {settings.image_max_size_mb}MB"
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            # 仅接受白名单内的真实格式，防止改扩展名绕过类型限制
            real_mime = Image.MIME.get(img.format or "", "")
            if allowed and real_mime.lower() not in allowed:
                raise FileUploadException(
                    f"图片实际格式与允许类型不符：{img.format or '未知'}"
                )
            # EXIF 方向修正后再重编码；新 Image 对象不带原 EXIF
            from PIL import ImageOps

            img = ImageOps.exif_transpose(img)
            max_side = int(settings.image_normalize_max_side or 0)
            if max_side > 0 and max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")

            quality = int(settings.image_jpeg_quality or 85)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            out = buf.getvalue()
            width, height = img.size
    except FileUploadException:
        raise
    except UnidentifiedImageError as e:
        raise FileUploadException("无法识别的图片文件") from e
    except (OSError, ValueError) as e:
        raise FileUploadException(f"图片处理失败：{e}") from e

    return NormalizedImage(
        data=out,
        width=width,
        height=height,
        content_type=OUTPUT_CONTENT_TYPE,
        content_hash=hashlib.sha256(out).hexdigest(),
        quality=quality,
    )
