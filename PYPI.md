# text-fetch

Find scientific papers, follow citations and convert PDFs, Markdown and plain
text to JATS XML for indexing with [LitKit](https://github.com/lanl/litkit).
Use text-fetch on its own or as part of [Chatty Suite](https://github.com/lanl/chatty).

The distribution is `chatty-text-fetch`. Run `text-fetch --help` or use
`import text_fetch` in Python. Try converting a local document offline.

```sh
text-fetch corpus import ./manual.md --out ./manual.xml
```

See the [user guide](https://github.com/lanl/text-fetch#readme) for literature
search, optional OCR engines, Docling and topic ranking.
