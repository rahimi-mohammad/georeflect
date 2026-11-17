# Literature

- `pdfs/<key>.pdf`: original paper.
- `parsed/<key>/paper.json`: text extracted on first read (metadata, abstract, sections, figure/table captions, equations).
- `parsed/<key>/figures/fig_<n>.png`: figure crops, referenced from `paper.json`.
- `index.csv`: one row per paper.

Key: `<first_author>_<year>_<short_title>`, lowercase, e.g. `wang_2025_vggt`.
Read `parsed/` first; open the PDF only if the parse lacks what is needed, then extend the parse.

`paper.json` fields: `key, title, authors, year, venue, url, parsed_on, pages, abstract, sections[{heading, text}], figures[{id, page, caption, image}], tables[{id, page, caption, content}], equations[{id, latex, context}]`.
