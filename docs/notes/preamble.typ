// Shared setup for the notes: package imports, show rules and notation macros.
// Each chapter starts with `#import "../preamble.typ": *`.
//
// Pinned package versions: check https://typst.app/universe for newer ones.
#import "@preview/physica:0.9.5": *
#import "@preview/equate:0.3.2": equate
#import "@preview/codly:1.3.0": *
#import "@preview/codly-languages:0.1.8": *
#import "@preview/cetz:0.4.1"
#import "@preview/lilaq:0.4.0" as lq

// Link to a file in the repository, shown as monospace text.
#let repo = "https://github.com/arham-lodha/kerr-pathtracer/blob/main/"
#let src(path) = link(repo + path, raw(path))


// Notation macros: define your conventions here once.

// Document-wide setup, applied in main.typ via `#show: notes`.
#let notes(body) = {
  set document(title: "Kerr Path Tracer: Notes")
  set page(paper: "a4", numbering: "1")
  set text(size: 11pt)
  set heading(numbering: "1.1")
  set math.equation(numbering: "(1.1a)")
  show: equate.with(breakable: true, sub-numbering: true)
  show: codly-init.with()
  codly(languages: codly-languages)
  body
}
