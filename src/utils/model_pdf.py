"""Utilities for exporting GAMSPy models to LaTeX/PDF."""

import shutil
import subprocess
from textwrap import dedent
from pathlib import Path
from typing import Optional


def _normalize_generated_path(src: Path, dst: Path) -> None:
    """Move a gamspy-generated file to the caller's intended path.

    gamspy's ``toLatex`` always names its output ``<model_name>.<ext>`` inside the
    target directory, whereas callers here expect ``<filename>.<ext>``. Any leftover
    at ``dst`` from earlier runs (including a stray directory produced by the old
    buggy call that passed a ``.tex`` path as the output directory) is removed first.
    """
    if src == dst:
        return
    if dst.is_dir():
        shutil.rmtree(dst)
    elif dst.exists() or dst.is_symlink():
        dst.unlink()
    if src.exists():
        src.replace(dst)


def _resolve_generated_tex_file(tex_path: Path, filename: str) -> Path:
    if tex_path.is_file():
        return tex_path

    if tex_path.is_dir():
        candidates = sorted(tex_path.glob("*.tex"))
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            preferred = tex_path / f"{filename}.tex"
            if preferred in candidates:
                return preferred

    raise RuntimeError(
        f"Could not locate the generated LaTeX file at {tex_path}. "
        "Expected a .tex file or a directory containing exactly one .tex file."
    )


def _escape_tex_text(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("#", r"\#")
        .replace("$", r"\$")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("_", r"\_")
        .replace("^", r"\textasciicircum{}")
        .replace("~", r"\textasciitilde{}")
    )


def _latex_body_from_repr(latex_repr: str) -> str:
    cleaned = latex_repr.strip()
    if cleaned.startswith("$") and cleaned.endswith("$"):
        cleaned = cleaned[1:-1]
    cleaned = cleaned.strip("\n")

    def _render_rpower(expression: str) -> str:
        token = "rPower("
        index = expression.find(token)
        if index == -1:
            return expression

        result = []
        cursor = 0
        while index != -1:
            result.append(expression[cursor:index])
            start = index + len(token)
            depth = 1
            position = start
            while position < len(expression) and depth > 0:
                current = expression[position]
                if current == "(":
                    depth += 1
                elif current == ")":
                    depth -= 1
                position += 1

            inner = expression[start : position - 1]
            split_index = None
            nested = 0
            for offset, current in enumerate(inner):
                if current == "(" or current == "{":
                    nested += 1
                elif current == ")" or current == "}":
                    nested -= 1
                elif current == "," and nested == 0:
                    split_index = offset
                    break

            if split_index is None:
                result.append(expression[index:position])
            else:
                base = _render_rpower(inner[:split_index].strip())
                exponent = _render_rpower(inner[split_index + 1 :].strip())
                result.append(f"\\left({base}\\right)^{{{exponent}}}")

            cursor = position
            index = expression.find(token, cursor)

        result.append(expression[cursor:])
        return "".join(result)

    return dedent(_render_rpower(cleaned)).strip()


def append_equations_to_tex(
    output_dir: str,
    filename: str,
    equations,
    section_title: str = "Equation Definitions",
) -> str:
    """Append a rendered equation block to the generated LaTeX file."""
    tex_path = _resolve_generated_tex_file(Path(output_dir) / f"{filename}.tex", filename)
    if not equations:
        return str(tex_path)

    rendered_blocks = []
    for equation in equations:
        equation_name = getattr(equation, "name", None) or getattr(equation, "latex_name", None) or "equation"
        equation_repr = equation.latexRepr() if callable(getattr(equation, "latexRepr", None)) else str(equation)
        equation_body = _latex_body_from_repr(equation_repr)
        rendered_blocks.append(
            "\n".join(
                [
                    f"\\subsection*{{\\texttt{{{_escape_tex_text(str(equation_name))}}}}}",
                    "\\begin{equation*}",
                    equation_body,
                    "\\end{equation*}",
                ]
            )
        )

    appendix = "\n".join(
        [
            "",
            "\\begin{landscape}",
            f"\\section*{{{_escape_tex_text(section_title)}}}",
            *rendered_blocks,
            "\\end{landscape}",
            "",
        ]
    )

    tex_text = tex_path.read_text(encoding="utf-8", errors="replace")
    if "\\usepackage{pdflscape}" not in tex_text:
        package_anchor = "\\usepackage{ltablex}"
        if package_anchor in tex_text:
            tex_text = tex_text.replace(package_anchor, package_anchor + "\n\\usepackage{pdflscape}", 1)
        else:
            tex_text = tex_text.replace("\\begin{document}", "\\usepackage{pdflscape}\n\\begin{document}", 1)
    end_document = r"\end{document}"
    if end_document in tex_text:
        tex_text = tex_text.replace(end_document, appendix + end_document, 1)
    else:
        tex_text = tex_text.rstrip() + appendix + end_document + "\n"

    tex_path.write_text(tex_text, encoding="utf-8")
    return str(tex_path)


def append_parameters_to_tex(
    output_dir: str,
    filename: str,
    parameters,
    section_title: str = "Parameter Definitions",
) -> str:
    """Append a rendered parameter block to the generated LaTeX file.
    
    This function works similarly to append_equations_to_tex but for Parameter objects.
    It extracts parameter names, domains, and descriptions to create a formatted
    parameter reference section in the LaTeX output.
    """
    tex_path = _resolve_generated_tex_file(Path(output_dir) / f"{filename}.tex", filename)
    if not parameters:
        return str(tex_path)

    rendered_blocks = []
    for param in parameters:
        # Get parameter name and domain
        param_name = getattr(param, "name", None) or getattr(param, "latex_name", None) or "parameter"
        param_domain = getattr(param, "domain", None)
        param_desc = getattr(param, "description", "") or ""
        
        # Format domain information
        domain_str = ""
        if param_domain:
            if hasattr(param_domain, '__iter__') and not isinstance(param_domain, str):
                domain_list = [str(d) for d in param_domain]
                domain_str = f"({', '.join(domain_list)})"
            else:
                domain_str = f"({param_domain})"
        
        # Create the parameter header with name and domain
        param_header = f"{param_name}{domain_str}"
        
        # Build the parameter block
        block_lines = [
            f"\\subsection*{{\\texttt{{{_escape_tex_text(str(param_header))}}}}}"
        ]
        
        # Add description if available
        if param_desc:
            block_lines.append(f"\\textit{{{_escape_tex_text(param_desc)}}}")
            block_lines.append("")  # Add spacing
        
        # For parameters, we show the domain and indicate it's data-driven
        if hasattr(param, "records"):
            block_lines.append(f"\\text{{Parameter defined over domain {domain_str}}}")
        else:
            # Try to get LaTeX representation if available
            param_repr = ""
            if callable(getattr(param, "latexRepr", None)):
                param_repr = param.latexRepr()
                param_body = _latex_body_from_repr(param_repr)
                block_lines.extend([
                    r"\begin{equation*}",
                    param_body,
                    r"\end{equation*}",
                ])
            else:
                block_lines.append(f"\\text{{Parameter: {param_name}}}")
        
        rendered_blocks.append("\n".join(block_lines))

    # Create the appendix section
    appendix = "\n".join(
        [
            "",
            r"\begin{landscape}",
            f"\\section*{{{_escape_tex_text(section_title)}}}",
            *rendered_blocks,
            r"\end{landscape}",
            "",
        ]
    )

    # Read existing content and append our new section
    tex_text = tex_path.read_text(encoding="utf-8", errors="replace")
    if r"\usepackage{pdflscape}" not in tex_text:
        package_anchor = r"\usepackage{ltablex}"
        if package_anchor in tex_text:
            tex_text = tex_text.replace(package_anchor, package_anchor + "\n" + r"\usepackage{pdflscape}", 1)
        else:
            tex_text = tex_text.replace(r"\begin{document}", r"\usepackage{pdflscape}" + "\n" + r"\begin{document}", 1)
    
    end_document = r"\end{document}"
    if end_document in tex_text:
        tex_text = tex_text.replace(end_document, appendix + end_document, 1)
    else:
        tex_text = tex_text.rstrip() + appendix + end_document + "\n"

    tex_path.write_text(tex_text, encoding="utf-8")
    return str(tex_path)


def export_model_to_pdf(
    model,  # ✅ Accept the GAMSPy Model object, not Container
    filename: str,
    output_dir: Optional[str] = None,
    compile_pdf: bool = True,
) -> str:
    """
    Export a GAMSPy model to PDF via GAMS tolatex.
    Requires: GAMS installed (not just GAMSPy).
    """
    output_path = Path(output_dir).resolve() if output_dir else Path.cwd()
    output_path.mkdir(parents=True, exist_ok=True)
    gms_path = output_path / f"{filename}.gms"
    tex_path = output_path / f"{filename}.tex"
    pdf_path = output_path / f"{filename}.pdf"

    # Step 1: Prefer GAMSPy native LaTeX export when available (avoids requiring GAMS).
    # gamspy's toLatex(path, *, generate_pdf) writes <path>/<model_name>.tex (and .pdf),
    # so we export into output_path and then normalize the result to <filename>.tex.
    try:
        tolatex = getattr(model, "toLatex", None)
        if callable(tolatex):
            model_name = getattr(model, "name", filename)
            model.toLatex(str(output_path), generate_pdf=compile_pdf)

            _normalize_generated_path(output_path / f"{model_name}.tex", tex_path)

            if compile_pdf:
                _normalize_generated_path(output_path / f"{model_name}.pdf", pdf_path)
                if pdf_path.exists():
                    return str(pdf_path)
                # gamspy didn't produce a PDF; try compiling the .tex ourselves.
                xelatex_exe = shutil.which("xelatex")
                if xelatex_exe is not None:
                    for _ in range(2):
                        subprocess.run([xelatex_exe, tex_path.name], check=True, cwd=str(output_path), capture_output=True, text=True)
                    if pdf_path.exists():
                        return str(pdf_path)
                return str(tex_path)
            return str(tex_path)
    except Exception:
        # If anything goes wrong in the GAMSPy path, fall back to GAMS implementation below.
        pass

    # As a compatibility fallback, export model to GMS file (this works in all GAMSPy versions)
    model.export(str(gms_path))

    # Step 2: Use GAMS tolatex to convert to LaTeX
    gams_executable = shutil.which("gams")
    if gams_executable is None:
        raise RuntimeError(
            "GAMS is not on PATH. Install GAMS and make sure the `gams` command is available before exporting."
        )

    try:
        subprocess.run(
            [gams_executable, gms_path.name, f"tolatex={tex_path.name}"],
            check=True,
            cwd=str(output_path),
            capture_output=True,
            text=True,
        )
        print(f"📄 LaTeX exported: {tex_path}")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "GAMS tolatex failed. Check the command output for details.\n"
            f"stdout:\n{e.stdout}\n"
            f"stderr:\n{e.stderr}"
        ) from e

    # Step 3: Compile to PDF (optional)
    if compile_pdf:
        pdflatex_executable = shutil.which("pdflatex")
        if pdflatex_executable is None:
            raise RuntimeError(
                "pdflatex is not on PATH. Install a TeX distribution and make sure the `pdflatex` command is available."
            )

        for _ in range(2):  # Resolve references
            subprocess.run(
                [pdflatex_executable, "-interaction=nonstopmode", tex_path.name],
                check=True,
                cwd=str(output_path),
                capture_output=True,
                text=True,
            )
        print(f"✅ PDF generated: {pdf_path}")
        return str(pdf_path)

    return str(_resolve_generated_tex_file(tex_path, filename))