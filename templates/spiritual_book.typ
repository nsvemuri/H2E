// H2E Print-Ready Spiritual Book Typst Template
// Supports IAST diacritics + Devanagari shlokas, mirrored trade margins,
// running headers, TOC, styled verse callouts, figures, and glossary appendix.

#let spiritual-book(
  title-english: "Untitled Book",
  title-hindi: "",
  subtitle: "",
  author: "",
  translator: "",
  paper-width: 6in,
  paper-height: 9in,
  margin-inside: 0.85in,
  margin-outside: 0.65in,
  margin-top: 0.8in,
  margin-bottom: 0.85in,
  body-font: ("Noto Serif", "Charter", "Georgia", "Iowan Old Style", "Kohinoor Devanagari"),
  devanagari-font: ("Noto Serif Devanagari", "Kohinoor Devanagari", "Devanagari MT"),
  body-size: 10.5pt,
  include-toc: true,
  body,
) = {
  set document(title: title-english, author: author)

  set page(
    width: paper-width,
    height: paper-height,
    margin: (
      inside: margin-inside,
      outside: margin-outside,
      top: margin-top,
      bottom: margin-bottom,
    ),
    header: context {
      let page-num = counter(page).get().first()
      if page-num <= 2 { return }
      // Suppress running header on pages that open a new level-1 chapter heading
      let ch-on-page = query(heading.where(level: 1)).filter(h => h.location().page() == page-num)
      if ch-on-page.len() > 0 { return }

      let prev-chapters = query(heading.where(level: 1).before(here()))
      let current-ch = if prev-chapters.len() > 0 { prev-chapters.last().body } else { title-english }

      set text(size: 8.5pt, fill: luma(110), style: "italic")
      if calc.even(page-num) {
        align(left, title-english)
      } else {
        align(right, current-ch)
      }
      v(-6pt)
      line(length: 100%, stroke: 0.35pt + luma(205))
    },
    footer: context {
      let page-num = counter(page).get().first()
      if page-num == 1 { return }
      set text(size: 9pt, fill: luma(90))
      align(center, str(page-num))
    },
  )

  set text(
    font: body-font,
    size: body-size,
    fill: luma(28),
    lang: "en",
  )

  set par(
    justify: true,
    leading: 0.72em,
    first-line-indent: 1.2em,
    spacing: 0.75em,
  )

  // Chapter headings open on a fresh page with contemplative spacing
  show heading.where(level: 1): it => {
    pagebreak(weak: true)
    v(1.1in)
    align(center)[
      #set par(first-line-indent: 0pt, justify: false)
      #text(size: 17pt, weight: "semibold", tracking: 0.03em, it.body)
      #v(0.18in)
      #line(length: 32%, stroke: 0.6pt + luma(150))
    ]
    v(0.35in)
  }

  show heading.where(level: 2): it => {
    v(0.22in)
    set par(first-line-indent: 0pt, justify: false)
    text(size: 12.5pt, weight: "semibold", fill: luma(45), it.body)
    v(0.08in)
  }

  // Title page
  align(center)[
    #set par(first-line-indent: 0pt, justify: false)
    #v(1.6in)
    #text(size: 22pt, weight: "bold", tracking: 0.02em, title-english)
    #if subtitle != "" [
      #v(0.14in)
      #text(size: 12pt, style: "italic", fill: luma(85), subtitle)
    ]
    #if title-hindi != "" [
      #v(0.28in)
      #text(font: devanagari-font, size: 14pt, fill: luma(80), title-hindi)
    ]
    #v(0.35in)
    #line(length: 36%, stroke: 0.6pt + luma(140))
    #if author != "" [
      #v(0.45in)
      #text(size: 12.5pt, author)
    ]
    #v(1fr)
    #if translator != "" [
      #text(size: 9pt, fill: luma(110), translator)
    ]
    #v(0.3in)
  ]

  // Optional Table of Contents
  if include-toc {
    pagebreak()
    v(0.5in)
    align(center)[
      #set par(first-line-indent: 0pt, justify: false)
      #text(size: 15pt, weight: "semibold")[Contents]
      #v(0.15in)
      #line(length: 25%, stroke: 0.5pt + luma(160))
    ]
    v(0.25in)
    outline(title: none, depth: 2, indent: 1.2em)
  }

  body
}

// Styled bilingual/monolingual verse block for Sanskrit shlokas & Hindi dohas
#let verse-block(
  devanagari: "",
  iast: "",
  english: "",
  devanagari-font: ("Noto Serif Devanagari", "Kohinoor Devanagari", "Devanagari MT"),
) = {
  v(0.14in)
  block(
    width: 100%,
    breakable: false,
    inset: (left: 14pt, right: 10pt, top: 8pt, bottom: 8pt),
    stroke: (left: 1.5pt + luma(165)),
    fill: luma(248),
    radius: (right: 3pt),
  )[
    #set par(first-line-indent: 0pt, justify: false, leading: 0.68em)
    #if devanagari != "" [
      #text(font: devanagari-font, size: 10.5pt, fill: luma(40), devanagari)
      #v(0.07in)
    ]
    #if iast != "" [
      #text(size: 9.5pt, style: "italic", fill: luma(75), iast)
      #v(0.08in)
    ]
    #if english != "" [
      #text(size: 10pt, fill: luma(22), english)
    ]
  ]
  v(0.14in)
}

// Centered figure with crisp caption
#let book-figure(image-path, caption: "") = {
  v(0.16in)
  figure(
    image(image-path, width: 84%, fit: "contain"),
    caption: if caption != "" {
      text(size: 9pt, style: "italic", fill: luma(75), caption)
    } else { none },
  )
  v(0.14in)
}

// Subtle footnote / translator note callout
#let note-callout(body) = {
  v(0.08in)
  block(
    width: 100%,
    inset: (left: 10pt, right: 8pt, top: 6pt, bottom: 6pt),
    stroke: (left: 0.9pt + luma(185)),
  )[
    #set par(first-line-indent: 0pt, justify: true, leading: 0.62em)
    #text(size: 9pt, fill: luma(65), body)
  ]
  v(0.08in)
}
