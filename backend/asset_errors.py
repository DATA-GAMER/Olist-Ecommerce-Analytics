"""Structured, path-free errors for required frozen assets."""

from fastapi import HTTPException


ASSET_ERROR_CODES = {
    "REQUIRED_ASSET_MISSING",
    "REQUIRED_ASSET_CORRUPTED",
    "REQUIRED_ASSET_UNREADABLE",
    "REQUIRED_ASSET_NOT_REGISTERED",
}


def asset_error(code: str, asset: str, feature: str, source_mode: str, message: str) -> HTTPException:
    return HTTPException(
        503,
        detail={
            "error_code": code,
            "asset": asset,
            "feature": feature,
            "source_mode": source_mode,
            "message": message,
        },
    )


def required_asset_missing(asset: str, feature: str, source_mode: str) -> HTTPException:
    return asset_error(
        "REQUIRED_ASSET_MISSING",
        asset,
        feature,
        source_mode,
        f"缺少必需冻结资产：{asset}。请恢复该文件或重新生成冻结发布资产。",
    )


def required_asset_corrupted(asset: str, feature: str, source_mode: str) -> HTTPException:
    return asset_error(
        "REQUIRED_ASSET_CORRUPTED",
        asset,
        feature,
        source_mode,
        f"冻结资产内容损坏或格式不符合合同：{asset}。请重新核对文件内容与 SHA256。",
    )


def required_asset_unreadable(asset: str, feature: str, source_mode: str) -> HTTPException:
    return asset_error(
        "REQUIRED_ASSET_UNREADABLE",
        asset,
        feature,
        source_mode,
        f"冻结资产当前不可读取：{asset}。请检查宿主文件权限。",
    )
