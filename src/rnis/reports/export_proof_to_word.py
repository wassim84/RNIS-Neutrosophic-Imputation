
import os
import re
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def main():
    # Paths
    artifact_dir = Path(r"C:\Users\QAF\.gemini\antigravity\brain\12fb1811-d01b-4728-a668-7e5725f6fa77")
    md_file = artifact_dir / "proof_of_superiority.md"
    output_docx = artifact_dir / "proof_of_superiority.docx"

    if not md_file.exists():
        print(f"Error: Markdown file not found at {md_file}")
        return

    # Create Document
    doc = Document()
    
    # Optional: Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(11)

    with open(md_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f"Reading {md_file}...")

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # 1. Headers
        if line.startswith("#"):
            level = len(line.split()[0])
            text = line.lstrip("#").strip()
            # python-docx supports Heading 1 to Heading 9
            if level > 9: level = 9
            doc.add_heading(text, level=level)
        
        # 2. Images: ![Alt](Path)
        elif line.startswith("![") and "](" in line:
            match = re.search(r'\!\[(.*?)\]\((.*?)\)', line)
            if match:
                alt_text = match.group(1)
                img_path = match.group(2)
                
                # Check path existence
                if os.path.exists(img_path):
                    try:
                        doc.add_picture(img_path, width=Inches(6.0))
                        last_paragraph = doc.paragraphs[-1] 
                        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    except Exception as e:
                        print(f"Failed to add image {img_path}: {e}")
                        p = doc.add_paragraph(f"[Image: {alt_text} - Failed to load]")
                else:
                    print(f"Image not found: {img_path}")
                    p = doc.add_paragraph(f"[Image: {alt_text} - Not Found]")

        # 3. Blockquotes: > Text
        elif line.startswith(">"):
            text = line.lstrip(">").strip()
            p = doc.add_paragraph()
            runner = p.add_run(text)
            runner.italic = True
            runner.font.color.rgb = RGBColor(80, 80, 80) # Dark gray
            p.style = 'Quote' # Requires Quote style, or just indent
            
            # Simple indentation fallback if Quote style behaves oddly
            p.paragraph_format.left_indent = Inches(0.5)

        # 4. Bullet points: * or -
        elif line.startswith("* ") or line.startswith("- "):
            text = line[2:].strip()
            # Check for bolding **Text**
            p = doc.add_paragraph(style='List Bullet')
            # Rudimentary bold parsing
            parts = re.split(r'(\*\*.*?\*\*)', text)
            for part in parts:
                if part.startswith("**") and part.endswith("**"):
                    run = p.add_run(part[2:-2])
                    run.bold = True
                else:
                    p.add_run(part)

        # 5. Horizontal Rule
        elif line.startswith("---"):
            p = doc.add_paragraph()
            p.add_run("__________________________________________________________________")

        # 6. Normal Text (skip empty lines)
        elif line:
            p = doc.add_paragraph()
            # Rudimentary bold parsing
            parts = re.split(r'(\*\*.*?\*\*)', line)
            for part in parts:
                if part.startswith("**") and part.endswith("**"):
                    run = p.add_run(part[2:-2])
                    run.bold = True
                else:
                    p.add_run(part)

        i += 1

    doc.save(output_docx)
    print(f"Successfully created: {output_docx}")

if __name__ == "__main__":
    main()
