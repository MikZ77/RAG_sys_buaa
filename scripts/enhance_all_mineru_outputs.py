#!/usr/bin/env python3
"""
批量增强所有MinerU输出：处理markdown_n目录下的所有文件
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# 直接读取配置
import os
BASE_DIR = Path(__file__).resolve().parent.parent
_env_file = BASE_DIR / ".env"
if _env_file.exists():
    with open(_env_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value

DATA_PATH = os.environ.get("DATA_PATH", str(BASE_DIR / "data"))
CUSTOM_QA_MODEL = os.environ.get("CUSTOM_QA_MODEL", "gemini-3-flash-preview")

# 统一使用 core.config 的 MARKDOWN_INPUT_DIR（支持自定义目录）
try:
    from core import config
    DEFAULT_MARKDOWN_ROOT = config.MARKDOWN_INPUT_DIR
except Exception:
    DEFAULT_MARKDOWN_ROOT = str(Path(DATA_PATH) / "markdown_n")

from utils.enhance_mineru_output import enhance_mineru_markdown


def main():
    """批量处理所有MinerU输出"""
    import argparse
    parser = argparse.ArgumentParser(description="批量增强 MinerU 输出的图片与表格")
    parser.add_argument(
        "--root",
        type=str,
        default=DEFAULT_MARKDOWN_ROOT,
        help=f"MinerU 根目录（即等价于 markdown_n 的一层，默认: {DEFAULT_MARKDOWN_ROOT}）",
    )
    args = parser.parse_args()
    
    markdown_root = Path(args.root)
    
    if not markdown_root.exists():
        print(f"❌ 目录不存在: {markdown_root}")
        return
    
    print("=" * 60)
    print("批量增强MinerU输出")
    print("=" * 60)
    print(f"处理目录: {markdown_root}\n")
    
    # 查找所有包含 auto 子目录的目录（MinerU 结构：根目录/子目录/auto/）
    auto_dirs = []
    for subdir in markdown_root.iterdir():
        if subdir.is_dir():
            auto_dir = subdir / "auto"
            if auto_dir.exists():
                auto_dirs.append(auto_dir)
    
    if not auto_dirs:
        print("❌ 未找到任何auto目录")
        return
    
    print(f"找到 {len(auto_dirs)} 个需要处理的目录\n")
    
    success_count = 0
    for idx, auto_dir in enumerate(auto_dirs, 1):
        print(f"\n[{idx}/{len(auto_dirs)}] 处理: {auto_dir.parent.name}")
        print("-" * 60)
        
        try:
            success = enhance_mineru_markdown(
                markdown_dir=auto_dir,
                enhance_images=True,
                enhance_tables=True,
                model=CUSTOM_QA_MODEL
            )
            
            if success:
                success_count += 1
                print(f"✓ {auto_dir.parent.name} 处理成功")
            else:
                print(f"⚠️  {auto_dir.parent.name} 处理失败")
        except Exception as e:
            print(f"❌ {auto_dir.parent.name} 处理出错: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print(f"处理完成: {success_count}/{len(auto_dirs)} 个目录成功")
    print("=" * 60)


if __name__ == "__main__":
    main()
