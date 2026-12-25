"""Build the English article and notes with Python Markdown and Pandoc 3."""
from pathlib import Path
from html import escape
import re
import struct
import subprocess
import markdown
from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SITE = "https://hitzjq.github.io/Circuit-HyperNet-Blog/"

FIGURES = {
    'assets/circuit_story_en.svg': ('figure-story', 'Figure 1', 1200, 920),
    'assets/method_overview.png': ('figure-method', 'Figure 2', None, None),
    'assets/training_protocol.png': ('figure-training', 'Figure 3', None, None),
    'assets/lean_tasks.png': ('figure-lean-tasks', 'Figure 4', None, None),
    'assets/lean_eval_protocol.png': ('figure-lean-protocol', 'Figure 5', None, None),
    'assets/hypernet_assisted_localization.png': ('figure-localization', 'Figure 6', None, None),
    'assets/hypernet_architecture.png': ('figure-architecture', 'Figure B.1', None, None),
}

SUPPORTING_NOTES = [
    ("probe_results_en.md", "probe_results.html", "section-4-2", "Section 4.2 · Compositional analysis"),
    ("composition_nodes_en.md", "composition_nodes.html", "section-4-3", "Section 4.3 · Compositional analysis"),
    ("localization_results_en.md", "localization_results.html", "section-5-2", "Section 5.2 · Functional nodes"),
    ("ttft_results_en.md", "ttft_results.html", "section-3-5", "Section 3.5 · Main experiments"),
]

NOTE_LINK_MAP = {md_name: html_name for md_name, html_name, _, _ in SUPPORTING_NOTES}

HEADER_HTML = '''  <header class="site-header">
    <a class="wordmark" href="index.html#top"><svg viewBox="0 0 32 32" width="29" height="29" aria-hidden="true"><path d="M7 8 16 5 25 13 16 25 7 20 7 8 16 15 25 13M16 5v20M7 20l18-7" fill="none" stroke="currentColor" stroke-width="1.4"/><g fill="currentColor"><circle cx="7" cy="8" r="3"/><circle cx="16" cy="5" r="3"/><circle cx="25" cy="13" r="3"/><circle cx="16" cy="25" r="3"/><circle cx="7" cy="20" r="3"/></g><circle cx="16" cy="15" r="3" fill="#cb9d86"/></svg><span>Circuit-HyperNet</span></a>
    <a class="header-link" href="__HEADER_LINK_HREF__">__HEADER_LINK_TEXT__</a>
  </header>'''


class TableGroups(Treeprocessor):
    """Restore spanning cells from the blank slots in the Markdown tables."""

    @staticmethod
    def span(row, start, count):
        cells = list(row)[start:start + count]
        assert len(cells) == count and all(not ''.join(c.itertext()).strip() for c in cells[1:])
        cells[0].set('colspan', str(count))
        cells[0].attrib.pop('style', None)
        for extra in cells[1:]:
            row.remove(extra)

    def run(self, root):
        for table in root.iter("table"):
            heading = table.find('thead')
            row = heading[0]
            body = table.find('tbody')
            # Tables 7, 9 and 10 share a two-tier heading.
            if not (row[0].text or '').strip():
                spans = {6: [(2, 3)], 7: [(5, 2), (3, 2), (1, 2)], 9: [(6, 3), (3, 3), (0, 3)]}
                for pos, width in spans[len(row)]:
                    self.span(row, pos, width)
                subhead = body[0]
                body.remove(subhead)
                heading.append(subhead)
                for cell in subhead:
                    cell.tag = 'th'
            for cell in heading.iter('th'):
                cell.set('scope', 'colgroup' if cell.get('colspan') else 'col')
            for data_row in body:
                if not data_row[0].text:
                    continue
                # Section labels and means in Tables 7, 9 and 13.
                end = next((i for i, cell in enumerate(data_row) if i and
                            ''.join(cell.itertext()).strip()), len(data_row))
                if end > 1:
                    self.span(data_row, 0, end)
                    if len(data_row) == 1:
                        data_row.set('class', 'panel-label')


class PaperTables(Extension):
    def extendMarkdown(self, md):
        md.treeprocessors.register(TableGroups(md), 'paper-tables', 21)


def article_markdown(text):
    """Render TeX to native MathML at build time, keeping the site self-contained."""
    formulas = []
    tags = {}

    def save(match):
        index = len(formulas)
        formula = match.group()
        tag = re.search(r"\\tag\{(\d+)\}\s*(?=\$\$$)", formula)
        if tag:
            tags[index] = tag.group(1)
            formula = formula[:tag.start()].rstrip() + "\n$$"
        formulas.append(formula)
        return f"FORMULA{index}TOKEN"

    text = re.sub(r"\$\$[\s\S]+?\$\$|\$[^$\n]+?\$", save, text)
    output = markdown.markdown(text, extensions=["extra", "sane_lists", PaperTables()])
    if not formulas:
        return output
    result = subprocess.run(
        ["pandoc", "-f", "markdown", "-t", "html", "--mathml", "--wrap=none", "--fail-if-warnings"],
        input="\n\n".join(formulas), encoding="utf-8", stdout=subprocess.PIPE, check=True,
    )
    rendered = re.findall(r"<math\b.*?</math>", result.stdout, re.S)
    if len(rendered) != len(formulas):
        raise ValueError("Check the mathematical notation in the Markdown source")
    for i, math in enumerate(rendered):
        marker = f"FORMULA{i}TOKEN"
        if formulas[i].startswith("$$"):
            tag = tags.get(i)
            anchor = f' id="eq-{tag}"' if tag else ""
            number = f'<span class="eq-number">({tag})</span>' if tag else ""
            output = output.replace(f"<p>{marker}</p>", f'<div class="equation"{anchor}>{math}{number}</div>')
        else:
            output = output.replace(marker, math)
    return output


def wrap_tables_and_links(rendered):
    rendered = re.sub(
        r'<table>.*?</table>',
        lambda match: '<div class="result-table" role="region" aria-label="Results table; scroll horizontally if needed" tabindex="0">'
        + match.group(0)
        + '</div>',
        rendered,
        flags=re.S,
    )
    for md_name, html_name in NOTE_LINK_MAP.items():
        rendered = rendered.replace(f'href="{md_name}"', f'href="{html_name}"')
    return re.sub(r'<a href="(https?://[^"]+)"', r'<a target="_blank" rel="noopener noreferrer" href="\1"', rendered)


def render_section(text, expected_figures):
    rendered = article_markdown(text)
    # Let supporting notes link back to individual numbered subsections.
    rendered = re.sub(r'<h3>(\d+)\.(\d+)\. ', r'<h3 id="section-\1-\2">\1.\2. ', rendered)
    rendered = re.sub(r'<h3>([A-E])\. ', r'<h3 id="appendix-\1">\1. ', rendered)
    rendered = re.sub(r'<p><strong>Table (\d+)\.</strong>', r'<p id="table-\1"><strong>Table \1.</strong>', rendered)
    pattern = r'<p><img alt="([^"]+)" src="(assets/[^"]+)"\s*/></p>\s*((?:<p><em>.*?</em></p>\s*)+)'

    def render_figure(match):
        alt, path, caption = match.groups()
        caption = caption.strip()
        anchor, title, width, height = FIGURES[path]
        if width is None:
            width, height = struct.unpack(">II", (ROOT / path).read_bytes()[16:24])
        tall_class = " story-figure--tall" if height > width else ""
        return f'''<figure class="story-figure{tall_class}" id="{anchor}">
  <div class="figure-toolbar"><span>{escape(title)}</span><button class="figure-open" type="button" aria-haspopup="dialog">Expand figure <span aria-hidden="true">↗</span></button></div>
  <a class="figure-fallback" href="{path}" target="_blank" rel="noopener" aria-label="Open the figure at full size"><img src="{path}" width="{width}" height="{height}" alt="{alt}" decoding="async"></a>
  <figcaption>{caption}</figcaption>
</figure>'''

    rendered, count = re.subn(pattern, render_figure, rendered, flags=re.S)
    assert count == expected_figures, f"Expected {expected_figures} figures, found {count}"
    return wrap_tables_and_links(rendered)


def note_excerpt(md_name):
    """Keep the standalone links as verbatim excerpts of the full article."""
    appendix = section_sources["appendix"]
    if md_name == "probe_results_en.md":
        _, body = appendix.split("**Probe evaluation (Section 4.2).** ", 1)
        return "Probe evaluation (Section 4.2).", body.split("**Feature selection and ablation.**", 1)[0].strip()
    if md_name == "composition_nodes_en.md":
        body = appendix.split("**Feature selection and ablation.** ", 1)[1]
        return "Feature selection and ablation.", body.split("#### Selecting and testing base-model features", 1)[0].strip()
    if md_name == "localization_results_en.md":
        body = appendix.split("#### Selecting and testing base-model features", 1)[1]
        return "Selecting and testing base-model features", body.split("### E. ", 1)[0].strip()
    if md_name == "ttft_results_en.md":
        title, body = section_sources["experiments"].split("### 3.5. ", 1)[1].split("\n", 1)
        return "3.5. " + title, body.strip()
    raise ValueError(f"Unknown note {md_name}")


def build_supporting_notes(article_html):
    for md_name, html_name, return_anchor, section_label in SUPPORTING_NOTES:
        if article_html.count(f'id="{return_anchor}"') != 1:
            raise ValueError(f"Missing or duplicate return anchor for {html_name}: {return_anchor}")
        title, body = note_excerpt(md_name)
        (ROOT / md_name).write_text(f"# {title}\n\n{body}\n", encoding="utf-8", newline="\n")
        body_html = wrap_tables_and_links(article_markdown(body.strip()))
        header = HEADER_HTML.replace("__HEADER_LINK_HREF__", f"index.html#{return_anchor}").replace(
            "__HEADER_LINK_TEXT__", "Back to article <span aria-hidden=\"true\">←</span>"
        )
        page_html = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>{escape(title)} · Circuit-HyperNet</title>
  <link rel="icon" href="assets/favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="styles.css?v=25">
</head>
<body>
  <a class="skip-link" href="#note-content">Skip to note</a>
{header}
  <main class="note-main" id="note-content">
    <div class="note-header">
      <a class="note-back" href="index.html#{return_anchor}"><span aria-hidden="true">←</span> Back to {escape(section_label)}</a>
      <h1>{escape(title)}</h1>
      <div class="note-meta"><span>Circuit-HyperNet</span><span class="meta-divider" aria-hidden="true">·</span><a href="{md_name}" download>Download Markdown <span aria-hidden="true">↓</span></a></div>
    </div>
    <article class="note-body article" aria-label="{escape(title)}">
{body_html}
    </article>
  </main>
  <footer class="site-footer"><span>Circuit-HyperNet</span><span>Article excerpt</span><a href="index.html#{return_anchor}">Back to article ←</a></footer>
</body>
</html>
'''
        (ROOT / html_name).write_text(page_html, encoding="utf-8", newline="\n")
        print("Built", ROOT / html_name)


SECTION_FILES = [
    ("abstract", "", "abstract_en.md", "Abstract", 0),
    ("motivation", "01", "motivation_en.md", "Introduction", 1),
    ("method", "02", "method_en.md", "Method", 2),
    ("experiments", "03", "experiments_en.md", "Main experiments", 2),
    ("analysis-1", "04", "analysis1_en.md", "Compositional analysis", 0),
    ("analysis-2", "05", "localization_en.md", "Functional nodes", 1),
    ("related-work", "06", "related_work_en.md", "Related work", 0),
    ("discussion", "07", "discussion_en.md", "Discussion", 0),
    ("references", "", "references_en.md", "References", 0),
    ("appendix", "", "appendix_en.md", "Appendices", 1),
]

article_title = "Circuit-HyperNet: Learning to Generate Weight Updates from Model Circuits"
author_markdown = """[Junqi Zhang](mailto:zjq91573@gmail.com)¹   [Jie Fu](mailto:jie.fu@iquestlab.com)²†

¹Peking University ²IQuest Research. Correspondence to: †Jie Fu &lt;[jie.fu@iquestlab.com](mailto:jie.fu@iquestlab.com)&gt;.

*Preprint. December 21, 2026.*"""
article_sections = []
section_content = {}
section_sources = {}
markdown_sections = []
for anchor, number, filename, short, figure_count in SECTION_FILES:
    section = (ROOT / filename).read_text(encoding="utf-8").strip()
    heading_line, body = section.split("\n", 1)
    assert heading_line.startswith("## "), filename
    heading = re.sub(r"^[1-7]\. ", "", heading_line[3:])
    section_sources[anchor] = section
    article_sections.append((anchor, number, heading, short))
    section_content[anchor] = render_section(body.strip(), figure_count)
    # The downloaded article needs working links outside the checkout.
    download = section
    for path in FIGURES:
        download = download.replace(f"]({path})", f"]({PUBLIC_SITE}{path})")
    for path, page in NOTE_LINK_MAP.items():
        download = download.replace(f"]({path})", f"]({PUBLIC_SITE}{page})")
    markdown_sections.append(download)

(ROOT / "article_en.md").write_text(
    "# " + article_title + "\n\n" + author_markdown + "\n\n" + "\n\n---\n\n".join(markdown_sections) + "\n",
    encoding="utf-8",
    newline="\n",
)

nav = "\n".join(
    f'<a href="#{anchor}"><span class="nav-number">{number or "—"}</span><span>{escape(short)}</span></a>'
    for anchor, number, _, short in article_sections
)
article = []
for anchor, number, heading, _ in article_sections:
    number_html = f'<span class="section-number">{int(number)}.</span> ' if number else ""
    heading_html = f'<div class="section-heading"><h2>{number_html}{escape(heading)}</h2></div>'
    section_body = section_content[anchor]
    article.append(
        f'<section id="{anchor}" class="article-section filled-section" aria-label="{escape(heading)}">{heading_html}{section_body}</section>'
    )
article_html = "\n".join(article)
for prefix, count in (("eq", 19), ("table", 14)):
    numbers = re.findall(fr'id="{prefix}-(\d+)"', article_html)
    if numbers != [str(i) for i in range(1, count + 1)]:
        raise ValueError(f"Check {prefix} numbering: {numbers}")

main_header = HEADER_HTML.replace('href="index.html#top"', 'href="#top"').replace(
    "__HEADER_LINK_HREF__", "#abstract"
).replace("__HEADER_LINK_TEXT__", 'Read the article <span aria-hidden="true">↗</span>')

html = '''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="color-scheme" content="light">
  <meta name="description" content="__DESCRIPTION__">
  <meta property="og:title" content="__ARTICLE_TITLE__">
  <meta property="og:description" content="__DESCRIPTION__">
  <meta property="og:type" content="article">
  <title>__ARTICLE_TITLE__</title>
  <link rel="canonical" href="https://hitzjq.github.io/Circuit-HyperNet-Blog/">
  <meta name="citation_publication_date" content="2026/12/21">
  <meta property="article:modified_time" content="2026-12-24">
  <meta name="citation_pdf_url" content="https://hitzjq.github.io/Circuit-HyperNet-Blog/Circuit-HyperNet.pdf">
  <meta name="citation_doi" content="10.5281/zenodo.25627093">
  <meta name="citation_title" content="__ARTICLE_TITLE__">
  <meta name="citation_author" content="Junqi Zhang">
  <meta name="citation_author_institution" content="Peking University">
  <meta name="citation_author_email" content="zjq91573@gmail.com">
  <meta name="citation_author" content="Jie Fu">
  <meta name="citation_author_institution" content="IQuest Research">
  <meta name="citation_author_email" content="jie.fu@iquestlab.com">
  <meta name="author" content="Junqi Zhang, Jie Fu">
  <link rel="alternate" type="application/pdf" href="Circuit-HyperNet.pdf" title="Download the report">
  <link rel="icon" href="assets/favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="styles.css?v=25">
  <script src="main.js?v=4" defer></script>
</head>
<body>
  <a class="skip-link" href="#abstract">Skip to article</a>
  __HEADER__
  <main id="top">
    <div class="hero">
      <h1>__ARTICLE_TITLE__</h1>
      <div class="hero-authors" role="group" aria-label="Authors and affiliations">
        <p class="author-names">
          <span><a href="mailto:zjq91573@gmail.com">Junqi Zhang</a><sup>1</sup></span>
          <span><a href="mailto:jie.fu@iquestlab.com">Jie Fu</a><sup>2</sup><sup>†</sup></span>
        </p>
        <p class="author-affiliations"><span><sup>1</sup> Peking University</span> <span><sup>2</sup> IQuest Research.</span></p>
        <p class="author-note">Correspondence to: <sup>†</sup>Jie Fu &lt;<a href="mailto:jie.fu@iquestlab.com">jie.fu@iquestlab.com</a>&gt;.</p>
        <p class="preprint-date"><em>Preprint. December 21, 2026.</em></p>
      </div>
      <div class="hero-meta"><a class="repo-link" href="https://github.com/Veri-Safe/circuit-hypernet" target="_blank" rel="noopener noreferrer" aria-label="View Circuit-HyperNet code on GitHub"><svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="currentColor"><path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12Z"/></svg>Code</a><a class="repo-link" href="Circuit-HyperNet.pdf" download>Download PDF</a><a class="repo-link" href="https://doi.org/10.5281/zenodo.25627093" aria-label="Report DOI 10.5281/zenodo.25627093">DOI</a></div>
    </div>
    <div class="reading-layout">
      <aside class="contents" aria-label="On this page"><p class="contents-label">IN THIS ARTICLE</p>__NAV__<a class="download-link" href="article_en.md" download>Full article as Markdown <span aria-hidden="true">↓</span></a></aside>
      <details class="mobile-contents"><summary>Contents</summary><nav aria-label="Article sections">__NAV__</nav></details>
      <article class="article" aria-label="Circuit-HyperNet research article">__CONTENT__</article>
    </div>
  </main>
  <footer class="site-footer"><span>Circuit-HyperNet</span><span>Learning to Generate Weight Updates from Model Circuits</span><a href="#top">Back to top ↑</a></footer>
  <dialog id="figure-dialog" aria-labelledby="figure-dialog-title">
    <div class="dialog-header"><h2 id="figure-dialog-title">Figure 1</h2><div class="dialog-actions"><button id="figure-zoom" type="button" aria-pressed="false">Actual size</button><button id="figure-close" type="button" autofocus>Close <span aria-hidden="true">×</span></button></div></div>
    <div class="figure-scroll"><img src="assets/circuit_story_en.svg" width="1200" height="920" alt="Three scenarios connecting internal computation, model errors, and parameter updates"></div>
  </dialog>
</body>
</html>
'''.replace("__ARTICLE_TITLE__", escape(article_title)).replace("__DESCRIPTION__", escape(section_sources["abstract"].split("\n", 1)[1].strip())).replace("__HEADER__", main_header).replace("__NAV__", nav).replace("__CONTENT__", article_html)

(ROOT / "index.html").write_text(html, encoding="utf-8", newline="\n")
print("Built", ROOT / "index.html")
build_supporting_notes(article_html)
