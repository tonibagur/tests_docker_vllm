"""Document structure analysis with PaddleOCR PP-StructureV3."""
import sys
import json
import paddle
from paddleocr import PPStructureV3

print(f"PaddlePaddle version: {paddle.__version__}")
print(f"CUDA available: {paddle.is_compiled_with_cuda()}")
print(f"GPU count: {paddle.device.cuda.device_count()}")

engine = PPStructureV3(
    lang="en",
    use_table_recognition=True,
    use_formula_recognition=True,
    format_block_content=True,
    markdown_ignore_labels=["header", "footer"],
)

if len(sys.argv) < 2:
    print("\nPP-StructureV3 loaded successfully. GPU ready.")
    print("Usage: python3 test_ocr.py <image_or_pdf_path>")
    sys.exit(0)

img_path = sys.argv[1]
print(f"\nProcessing: {img_path}")

for page_idx, result in enumerate(engine.predict(img_path)):
    print(f"\n{'='*60}")
    print(f"PAGE {page_idx + 1}")
    print(f"{'='*60}")

    # Regions with reading order
    print(f"\n--- Regions (reading order) ---")
    for i, block in enumerate(result["parsing_res_list"]):
        label = getattr(block, "block_label", "unknown")
        bbox = getattr(block, "block_bbox", [])
        content = getattr(block, "block_content", "").strip()
        preview = content[:120].replace("\n", " ")
        if len(content) > 120:
            preview += "..."
        print(f"  [{i+1:3d}] {label:<20s} bbox={bbox}")
        print(f"        {preview}")

    # Full markdown
    print(f"\n--- Markdown ---")
    print(result.markdown)
