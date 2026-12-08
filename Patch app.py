"""
patch_app.py - applies the 4 UI edits to your app.py automatically.

Run in the folder that has app.py and ui_theme.py:
    python patch_app.py
Your original is saved as app_backup.py.
"""
import re
import shutil
from pathlib import Path

src = Path("app.py")
text = src.read_text(encoding="utf-8")

if "ui_theme" in text:
    raise SystemExit("app.py is already updated (it already uses ui_theme). Nothing to do.")

shutil.copy(src, "app_backup.py")

# 1) accent colour
text = text.replace("#0f766e", "#3b6fe0")
print("1/4 colour changed")

# 2) old CSS + hero banner -> ui.apply_theme()
start = text.find('st.markdown(\n    """\n<style>')
end_marker = "unsafe_allow_html=True,\n)\n"
end = text.find(end_marker, start)
if start == -1 or end == -1:
    raise SystemExit("Step 2 failed: could not find the CSS/hero block. Send me this message.")
end += len(end_marker)
text = text[:start] + "import ui_theme as ui\nui.apply_theme()\n" + text[end:]
print("2/4 CSS and hero block replaced")

# 3) sidebar menu above the control panel
marker = "L = {}\nwith st.sidebar:"
if marker not in text:
    raise SystemExit("Step 3 failed: could not find 'L = {}' before 'with st.sidebar:'. Send me this message.")
text = text.replace(marker, "page = ui.sidebar_nav()\n" + marker, 1)
print("3/4 sidebar menu added")

# 4) st.tabs(...) -> page containers
pattern = re.compile(r"\(tab_over,.*?\)\s*=\s*st\.tabs\(\[.*?\]\)", re.DOTALL)
new_block = ("ui.page_header(page)\n"
             "(tab_over, tab_data, tab_insights, tab_seg, tab_predict, tab_batch, tab_whatif, tab_plan, tab_perf,\n"
             " tab_about) = ui.page_containers(page)")
text, n = pattern.subn(lambda m: new_block, text, count=1)
if n == 0:
    raise SystemExit("Step 4 failed: could not find the st.tabs(...) statement. Send me this message.")
print("4/4 tabs replaced")

src.write_text(text, encoding="utf-8")
print("\nDone. Updated app.py saved (original kept as app_backup.py).")
print("Now run:  python -m streamlit run app.py")