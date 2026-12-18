# Changelog

All notable changes to text-fetch will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- The Python distribution is now `chatty-text-fetch`. The command remains `text-fetch` and the Python import remains `text_fetch`.

## [0.6.0] - 2026-12-12

### Changed
- **Breaking:** four error codes exit with new statuses, so that each code means the same exit status in text-fetch, chatty and LitKit: `offline_mode` 4 → 6, `rate_limited` 5 → 9, `auth_required` 6 → 10 and `network_error` 7 → 11. These statuses apply with `--json`; without it, `offline_mode` exits 6 and the other three still exit 1. The `exit_code` field of a JSON error reports the new statuses. The codes themselves and the other statuses are unchanged. A script that branches on the old numbers should read `error.code` from the JSON error, or use the [suite exit statuses](https://github.com/lanl/chatty/blob/main/docs/agent-skill/SKILL.md#suite-exit-statuses) that the README's "Scripts and AI agents" section links to. ([#106](https://github.com/lanl/text-fetch/pull/106))

## [0.5.0] - 2026-12-04

### Added
- Search by author. `--orcid` on `fetch`, `pmc fetch` and `europepmc fetch` finds records indexed with that ORCID iD. For a name search, an `author_disambiguation` policy in the search config scores each candidate by ORCID, affiliations, coauthors and topic, and takes explicit `accept` and `reject` lists. The dry run explains each decision, and a workspace keeps the decisions for `--update`. OSTI records keep their authors' ORCIDs and affiliations. See "Search for a specific author" in the README. ([#97](https://github.com/lanl/text-fetch/pull/97))
- Choose papers before downloading. `fetch --dry-run --candidates FILE` exports the identifiers, titles, abstracts and source metadata of up to `--candidate-limit` papers per source. `--rank-by "topic"` orders them offline by SPECTER2 similarity (install the `rank` extra and cache `allenai/specter2_base`), and `--rank-by-seed-links` orders an expansion by its links to the seeds. `--from-candidates FILE` fetches exactly the rows of an edited file and records its digest in the workspace. ([#98](https://github.com/lanl/text-fetch/pull/98))
- Publication types. Repeat `--include-type`, `--exclude-type` and `--prefer-type` on `fetch`, `pmc fetch` and `europepmc fetch`, or set `include_types`, `exclude_types` and `prefer_types` in a search config, to select or put first reviews, meta-analyses and other types. Previews report how many papers each filter removed and warn about retractions, and the workspace records each saved article's types and whether it was retracted. ([#102](https://github.com/lanl/text-fetch/pull/102))
- `--date-from` and `--date-to` on `fetch`, `pmc fetch` and `arxiv fetch`, and as new names for `--start-date` and `--end-date` on `biorxiv fetch` and `medrxiv fetch`. Dates are inclusive and either bound can be given alone. arXiv uses UTC submission dates through the end of the last day, and PMC filters on publication date. ([#100](https://github.com/lanl/text-fetch/pull/100))
- Citation expansion has its own date range, `--expansion-date-from` and `--expansion-date-to` (`expansion_date_range` in a config), applied to linked papers at every hop. By default linked papers can come from any year. ([#100](https://github.com/lanl/text-fetch/pull/100))
- `osti fetch --keep-pdfs` (`source_options.osti.keep_pdfs` in a config) keeps each original PDF under `pdfs/osti/`, also when conversion fails, and fills in the original for articles already in a workspace. `workspace clear` removes the kept PDFs. ([#91](https://github.com/lanl/text-fetch/pull/91))
- `pdf batch` takes `--json` and `--offline`. ([#94](https://github.com/lanl/text-fetch/pull/94))

### Changed
- The package description and keywords cover paper search, citation expansion and local document import. ([#90](https://github.com/lanl/text-fetch/pull/90))

### Fixed
- A Europe PMC fetch of explicit PMCIDs removes repeated IDs before applying the paper limit, and spends the limit on papers that pass the type filters. Preview, download and citation expansion select the same papers. ([#95](https://github.com/lanl/text-fetch/pull/95))
- In offline mode, `pdf batch --resolve-ncbi` stops before it reads any PDF, creates a workspace or sends a request. ([#94](https://github.com/lanl/text-fetch/pull/94))
- The next PDF batch removes staging folders that an interrupted batch left behind. Staging folders left by earlier versions are not removed; delete them by hand once no older text-fetch process is running. ([#96](https://github.com/lanl/text-fetch/pull/96))
- Granite-Docling no longer turns one line of a scanned page into several identical paragraphs. Repeated text is checked against the page image first. ([#99](https://github.com/lanl/text-fetch/pull/99))
- When an interrupted write leaves a folder, link or special file where a workspace article should be, the workspace moves it to `.text-fetch/displaced-article-*/` and restores the article from its staged or earlier copy. ([#103](https://github.com/lanl/text-fetch/pull/103))

## [0.4.0] - 2026-12-03

### Added
- Options for scripts and AI agents on `fetch`, `corpus import`, `workspace`, `pmc`, `europepmc`, `biorxiv`, `medrxiv`, `arxiv`, `chemrxiv` and `osti` ([#70](https://github.com/lanl/text-fetch/issues/70)). See "Scripts and AI agents" in the README.
  - `--json` prints the result as one JSON object on stdout, with `schema_version`, `command`, `ok` and the warnings logged, and leaves out progress and other text for people. An error is a JSON object on the last line of stderr with a stable `code` and exit status: `usage_error` and `cap_required` 2, `not_found` 3, `offline_mode` 4, `rate_limited` 5, `auth_required` 6, `network_error` 7, `confirmation_required` 8, `interrupted` 130, and `error` 1 for the rest. A command run with `--json` never prompts.
  - `--dry-run` on every fetch command searches each source and reports how many papers match, how many the caps select, whether the caps cut the list, and up to 10 sample papers with their titles, DOIs, PMC IDs and PubMed IDs, before anything is downloaded. Without `--json`, it then asks whether to fetch; with `--json`, it only previews.
  - `--yes` (`-y`) answers every confirmation on the fetch commands, `pmc sync` and `workspace clear`.
  - `--max-papers` is another name for `--max-results`, and `pmc fetch` takes them (it fetched every match before). With `--json`, a search with no cap stops with `cap_required` unless `--max-results` (and, for an expansion, `--max-expansion`) is given, which can be `all`. `pmc sync --max-files` takes `all`, and with `--json`, `--download` needs it. Results report the caps and whether they cut the search.
  - `--offline`, or `TEXT_FETCH_OFFLINE`, `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` set to `1`, stops a command that needs the network before it sends a request, with `offline_mode` (exit status 4). `corpus import`, `tarball`, `workspace status`, `workspace build`, `workspace update --dry-run` and `pmc status` work offline.
- In the Python API, `expand_papers` reports in `expansion_stats` whether `max_expansion` stopped the expansion (`max_reached`) and how many papers it is known to have left out (`truncated_by_max`), and `text_fetch.common.error_code` gives the error code of a failed request. `EuropePMCClient` and `BiorxivClient` keep the HTTP error behind a failed search as the cause of the error they raise. `text_fetch.preview` previews a search without downloading (`preview_source` for a search config, and a function per source), `NCBIClient.summarize_pubmed` returns the title, date, DOI and PMCID of PubMed records, and `BiorxivClient.first_listing_page` and `BiorxivClient.europepmc_query` expose the first page of a listing and the Europe PMC query for a server's preprints.
- OSTI.GOV source for U.S. Department of Energy technical reports, journal articles, conference papers, theses and patents. `text-fetch osti fetch` searches records with public full text by terms, author, product type and publication date, or fetches records by OSTI ID or URL, and converts each PDF to JATS with GROBID. `osti` also works as a source in `text-fetch fetch` configs and in `text-fetch workspace update`. `--update` fetches records OSTI.GOV added or changed since the last complete run. In a workspace, a record whose DOI is already there isn't downloaded, and a record without a DOI, such as a patent, is fetched once. Authors must be written `"Last, First"` or as a surname, since OSTI.GOV matches initials to the wrong records. In a search config, `source_options.osti.author` gives OSTI.GOV its own author name and `source_options.osti.categories` lists product types. The Python API adds `OstiClient`, `OstiRecord` and `fetch_osti`.
- `text-fetch corpus import` continues past corrupt, encrypted, image-only, empty and unreadable files, gives the reason for each, and ends with a summary. `--strict` stops at the first bad file instead and keeps any existing archive. ([#74](https://github.com/lanl/text-fetch/pull/74))
- `corpus import` writes uncompressed `.tar` archives, and `--out-dir` splits a large folder into shards (`--format`, `--shard-size`, `--shard-bytes`, `--shard-prefix`) with a `--manifest` that `litkit --tar-manifest` reads. `--rank` and `--world-size`, or `--slurm-array`, divide the files among HPC jobs, and `--tmp-dir` stages the output on node-local disk. ([#74](https://github.com/lanl/text-fetch/pull/74))
- `corpus import` finds the PDF pages that need OCR and recognizes only those, offline. `--ocr auto|force|off` chooses the pages and `--ocr-engine auto|vision|tesseract|off` the engine: Apple Vision on macOS 14 or later, or a local Tesseract executable. Install the `ocr` extra, or `ocr-macos` for Apple Vision. ([#75](https://github.com/lanl/text-fetch/pull/75), [#78](https://github.com/lanl/text-fetch/pull/78))
- `corpus import --pdf-backend docling` converts PDFs with IBM Granite-Docling into JATS with equations, tables and physical page sections. Install the `docling` extra (PyTorch and Transformers), or `docling-macos` for MLX on Apple Silicon. It loads only SafeTensors weights and honors `HF_HOME` and `HF_HUB_OFFLINE=1`. The default, `--pdf-backend auto`, uses Granite-Docling when it is installed and cached and no OCR mode or engine is chosen, and otherwise `fast` with per-page OCR. With PyTorch 2.6 on Apple Silicon, Granite-Docling runs on the CPU, and an explicit MPS request stops with an explanation. `text-fetch pdf batch --corpus-source` records each PDF's path relative to `--dir` in the JATS it generates. ([#77](https://github.com/lanl/text-fetch/pull/77), [#78](https://github.com/lanl/text-fetch/pull/78))

### Changed
- `--update` selects papers by when they became available, not by publication date. Europe PMC fetches the papers whose full text it received since the last complete fetch (`FT_CDATE`). It used to filter on the publication date (`FIRST_PDATE`), so full text released months after publication, such as after an embargo, was never fetched. PMC repeats the whole search and skips the papers already in the workspace without downloading them, since no PubMed date says when PMC received the full text. arXiv, bioRxiv, medRxiv and ChemRxiv go by posting date, as before. A date range in the search still filters on publication date.
- With citation expansion, `--update` expands only from the seeds whose full text arrived since the last complete fetch, in both `text-fetch fetch` and `text-fetch europepmc fetch`. It used to expand from every seed again. An update therefore doesn't find new papers that cite seeds fetched earlier; a fetch without `--update` does.
- A workspace's update date for a source is when the search of its last complete fetch ran, and it moves only after a complete fetch: the search succeeded and every paper it found was saved or already in the workspace. A fetch of a list of IDs (Europe PMC `--pmcid`, bioRxiv and medRxiv `--doi`, ChemRxiv item IDs) isn't a search and doesn't set it. With citation expansion, it is set once the seeds and the expanded papers are all fetched, to when the seed search ran, and not if a citation list or PMID lookup failed. Workspaces made by earlier versions may hold dates later than papers that were never fetched, after failed or skipped runs or any arXiv update. Run one fetch without `--update` to catch up.
- `text-fetch workspace clear` also removes the update dates, the checkpoints of unfinished fetches and the saved expansion plan, with or without `--keep-history`.
- `text-fetch workspace update` updates every source with a recorded search, and repeats the whole search for one with no complete fetch, such as after `workspace clear`. It exits with status 1 when a source fails or no source is updated. For a search made with `text-fetch europepmc fetch --expand`, it fetches the new seeds without expanding them and keeps the update date, so a later `text-fetch europepmc fetch --expand --update` expands them.
- In the Python API, `Workspace.update_source_record` takes `searched_at`, `Workspace.has_file` checks for a saved file, and `text_fetch.europepmc.filter_full_text_since` adds the update filter to a Europe PMC query. `fetch_europepmc` takes `set_update_date`, and doesn't set the date for a list of `pmcids`.
- Each source keeps its resume checkpoint in its own file, `.text-fetch/checkpoint-<source>.json`, and won't resume from a file written for another source. The old shared `.text-fetch/checkpoint.json` is no longer read, so a fetch interrupted before upgrading starts over.
- In the Python API, `get_checkpoint_path`, `load_checkpoint_if_exists` and `clear_checkpoint` take the source as a second argument. `finish_checkpoint` saves a checkpoint at the end of a fetch, or removes it once every paper is complete.
- With `--expand` or `--from-plan`, `text-fetch fetch` saves Europe PMC files in the `europepmc` folder of the output directory, as it does without those options. Archives made with `--tarball` list them under `europepmc/`. They used to go directly in the output directory. The dry-run plan file stays at `<out>/.expansion_plan.json`.
- `text-fetch fetch --dry-run` previews every source of the search, with or without an expansion, and asks before fetching; `--yes` fetches without asking. It can't be used with `--from-plan`. It used to preview only a Europe PMC expansion and ignore the other sources, which were fetched without a preview.
- With `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1` set, as for an offline Hugging Face setup, the commands that search or download stop with an offline error. Unset them, or set them to `0`, for those commands.
- `text-fetch workspace clear` takes `--yes` and `-y` as well as `--force` and `-f`.
- An expansion plan saved by `--dry-run` records how many papers the seed search matched and a few samples, so a preview of a saved plan shows them without searching again.
- With an expansion, `text-fetch fetch` saves its plan to `.expansion_plan.json` at the top of the output directory or workspace before downloading, as `--dry-run` does, so `--resume` can fetch it.
- `--expansion-depth` must be at least 1. In a search config, `expand_references` and `expand_citations` must be true or false, `expansion_depth` a positive integer, and `max_expansion` a nonnegative integer. Other values, such as `"expand_references": "false"`, are refused.
- In the Python API, the expansion arguments of `unified_fetch` default to `None`, which uses the config's settings, and `max_expansion=0` means no cap. Given with a config, `expansion_plan` is fetched for the `europepmc` source. `fetch_europepmc` takes `checkpoint_name` and `keep_checkpoint`, and reports `unfinished`. `EuropePMCClient.lookup_pmids` reports PMIDs whose lookup failed, and `resolve_expanded_pmcids` finds the PMCIDs of expanded papers.
- `text-fetch fetch` with the `europepmc` source or `--from-plan`, and `text-fetch europepmc fetch`, need an NCBI email. Without one, they used to download nothing and report success.
- In the Python API, `unified_fetch` raises `ValueError` for a dry run it can't preview and for an expansion plan without an email. A dry run raises `requests.RequestException` when the Europe PMC search fails; it used to return a preview with no seeds. The `europepmc` source without an email is reported as a failed source.

### Removed
- `scripts/start_grobid_with_ocr.sh`. It started the `-full` GROBID image as "GROBID with Tesseract", but that image has no OCR. Use `scripts/start_grobid.sh`, and `--ocr` with OCRmyPDF installed.
- `GROBIDClient.has_ocr_support()`, which guessed at OCR support from GROBID's version. GROBID has none.

### Fixed
- ChemRxiv searches work again: they use Crossref posting dates and versioned DOIs instead of the retired ChemRxiv API. Crossref has no ChemRxiv categories, so `chemrxiv fetch --category` now stops with a usage error. ([#63](https://github.com/lanl/text-fetch/pull/63))
- `text-fetch europepmc fetch --dry-run` without an expansion downloaded every paper the search found, with no preview. It now previews the search and asks before fetching.
- The expansion dry-run report never said when `--max-expansion` cut the expansion: its "Truncated by max_expansion" line was never shown. It now shows how many papers the cap is known to have left out, and says when the cap stopped the expansion.
- `text-fetch europepmc fetch --expand --dry-run` downloaded the seed papers before showing the preview and asking. It now downloads nothing until the preview is accepted, and then fetches the plan it showed without searching or expanding again.
- A refused change to a workspace article, such as a locked file or a read-only folder, no longer stops the workspace from opening ([#72](https://github.com/lanl/text-fetch/issues/72)). When `pdf batch` reran a PDF whose article moved between `valid/` and `incomplete/` while the old copy was locked, or replaced an article held open on Windows, the refused delete or rename left an unfinished change that every later write and every open of the workspace tried again and failed on: the batch stopped with a traceback, later PDFs weren't saved, and the workspace couldn't be opened until the file was unlocked. The same happened to a new article from any source whose folder refused it. That article is now an error and stays as it was, the rest of the batch is saved, and a change found unfinished on open is undone when it can't be finished, including one an earlier version left. A read-only article now stays where it is, as it already did when replaced in its own folder: moving it to the other folder is an error until it's writable again (on Windows it could be renamed but not deleted, and the move left a hidden copy that blocked later moves). Moving an article that is a symbolic link out of its folder is now an error that changes nothing; it used to leave the workspace unopenable, and a workspace left that way opens again. An I/O error looking up an article that `pdf batch` replaces or moves (a failing disk, a stale network file handle) is now an error that changes nothing, and a change it interrupts is finished once the error clears; on Python 3.14 the rerun was saved as a second article. The same holds for the workspace's journal, an article's spelling on a case-insensitive volume, the manifest and the search records: on Python 3.14 an I/O error reading them could lose a change's new version, keep a stale DOI, publish an empty manifest, or overwrite a search's record. Without a workspace, a refused move used to leave the article in both folders; the old copy is now the only one.
- `text-fetch pdf batch --ocr` now does OCR. GROBID does no OCR and has no `ocr` setting, and the `-full` GROBID image adds deep-learning models, not Tesseract. text-fetch used to check GROBID's version for OCR support: against a standard GROBID every PDF failed, and against an image whose version mentioned `full` it sent an `ocr` field that GROBID ignored, so scans came back without text. With `--ocr`, text-fetch now runs OCRmyPDF (`--skip-text --rotate-pages --deskew --output-type pdf`) on each PDF before GROBID, which needs `ocrmypdf` on PATH. Without it, the command stops before creating a workspace or output folder. If OCRmyPDF reports a problem that would stop it on every file, such as a missing Tesseract, the batch stops at that file with an error. If OCRmyPDF can't process one file, such as an encrypted PDF, text-fetch extracts the original PDF and caches that under the plain mode, so GROBID gets it once; the result's notes include `ocr_failed`, the summary counts it, and each run tries OCR again. See "OCR for scanned PDFs" in the README.
- OCR output is cached as `<sha1>.fulltext-ocrmypdf.tei.xml` (or `header-ocrmypdf`). Earlier versions cached TEI under `fulltext-ocr` and `header-ocr` without doing OCR, so those entries are no longer read, and `--legacy-tei-mode fulltext-ocr` and `header-ocr` reuse old TEI as the `fulltext` and `header` extractions they are. Both used to be reused as OCR output, so `--ocr` skipped OCR for those PDFs.
- In a workspace, when a PDF's new extraction has a DOI that another article owns, `pdf batch` skips it and now removes the article that PDF's earlier extraction saved under another DOI or none, with its DOI index entry and counts, and reports it: a `removed_earlier_article` note and `Earlier articles removed: N` in the summary. The article used to stay, so the workspace held two articles for one paper, such as a scan's article from a run without OCR beside the PMC article whose DOI the OCR'd scan has ([#64](https://github.com/lanl/text-fetch/issues/64)). It is removed when the DOI's owner isn't a PDF's article, or is the article of a PDF this batch saved or found unchanged, wherever that PDF comes in the batch. Otherwise it is kept and reported (`kept_earlier_article`, `Earlier articles kept: N`): when the owner's file is missing, or the owner belongs to another PDF the batch didn't confirm as current, such as one in another folder, one GROBID failed on, or one whose own earlier article is stale. An earlier article linked to a file outside its folder isn't removed, and its PDF is reported as an error. As before, an article that already has a DOI keeps it.
- In a workspace, `pdf batch` gives each DOI to the first PDF in the batch that claims it, as a fresh run does, also when the DOI is held by another PDF's earlier article ([#71](https://github.com/lanl/text-fetch/issues/71)). It now extracts every PDF before it saves any article, keeping the extractions in a temporary folder in `.text-fetch/` until then, and then saves them in input order. Each PDF is still sent to GROBID once. On main, a PDF whose DOI another PDF's earlier article held was skipped: its paper was missing until a later run when the other PDF came later in the input, and PDFs that took each other's DOIs (a swap, a rotation) kept the wrong DOIs on every run. In 1500 random histories of reruns, the first rerun now matches a fresh run in all of them, against 926 on main. An article still keeps a DOI its PDF still claims, and a DOI held by an article the run can't change (another source's, or the article of a PDF that isn't in the batch or that GROBID failed on) stays there, with the earlier article of the PDF that claims it kept and reported. A stop while extracting changes nothing, and an article whose file is spelled otherwise on disk (a case-insensitive volume) is now updated, including a class change; a stop while saving leaves each DOI indexed to an article of its paper, and the next run finishes the job.
- `scripts/start_grobid.sh` checks that Docker is installed and running before it starts GROBID, and says how to fix it if not. The README has a new "Setting up GROBID" section for macOS (Colima), Linux and shared GROBID servers.
- In the Python API, `GROBIDClient.process_pdf(..., ocr=True)` and `pdf_to_jats(..., ocr=True)` run OCRmyPDF first and raise `OCRUnavailableError` or `OCRFailedError` (from `text_fetch.ocr`), both subclasses of `OCRError`; `GROBIDOCRError` is now another name for `OCRError`.
- `text-fetch pdf batch --no-tei` submits each PDF to GROBID once and uses that response for JATS, preserving the body extracted by `--ocr`. Conversion also finishes if TEI caching fails. Interrupted writes preserve previously saved JATS, and a rerun replaces a truncated TEI cache entry with a fresh extraction. Batch totals count an article as saved only after its JATS write succeeds.
- The Python `process_pdf_batch()` API uses the bundled TEI-to-JATS stylesheet when called without a stylesheet from a directory that has no `tei2jats.xsl` of its own.
- JATS validation uses the article's own title, abstract and body. A reference title or a sub-article can no longer qualify an otherwise empty parent article. The validator reads PMC identifiers from the same article's front matter and honors XML file encodings.
- `tarball create --include-incomplete` includes well-formed incomplete articles with validation enabled. The command and embedded validation summary report valid, incomplete and invalid files separately. The Python helper `validate_and_collect_stats` returns incomplete files and their count in `incomplete_files` and `incomplete_count`.
- `tarball create` records the arguments needed to repeat the command in its provenance and prints the final archive size. An empty selection with an existing output archive now preserves the archive and returns a nonzero exit status.
- arXiv `--update` fetched nothing. The arXiv API rejects the open date range it sent, `submittedDate:[20250101 TO *]`, with HTTP 500. It now sends a closed range.
- Europe PMC `--update` through `text-fetch fetch`, or with `text-fetch europepmc fetch --query`, searched everything again: the update date was dropped from a query that was given or built from a config.
- A Europe PMC update whose papers were all skipped, for example for want of an NCBI email, moved the update date, so the next update missed those papers. A citation expansion moved it once the seeds were fetched, even when fetching the expanded papers then failed.
- After `text-fetch workspace clear`, `--update` fetched nothing older than the last run, and `--resume` skipped papers that an earlier checkpoint listed as done, so the workspace stayed empty.
- `text-fetch workspace update` skipped every source of a workspace built by `text-fetch fetch` and reported success. It now repeats the search as run, which `text-fetch fetch`, `text-fetch pmc fetch` and `text-fetch arxiv fetch` save in the workspace's search record; older records use the config file they name.
- `text-fetch workspace update` downloaded no Europe PMC papers, because it didn't pass the NCBI email on, and it dropped a Europe PMC search's date range. It can now repeat PMC and arXiv searches made with `--config-file` or `--categories`, and it no longer takes a fetch of a PMC ID list for the search to repeat, which would have searched all of Europe PMC.
- ChemRxiv `--update` starts at the later of `--date-from` and the update date. It used to replace a later `--date-from`.
- `text-fetch fetch --expand` downloads the expanded papers. Europe PMC lists citations and references by PMID, without a PMCID, so the PMCIDs are now looked up in batches, as `text-fetch europepmc fetch --expand` does. The dry run and the summary report how many expanded papers have no PMCID, and how many PMID lookups failed. Only the seed papers used to be downloaded, and saved plans listed no expanded papers.
- `text-fetch fetch --expand --resume` fetches the saved expansion plan instead of searching and expanding again, and skips the papers already saved. The seed and expanded papers each have a checkpoint, and both are kept until every paper in the plan is done. Once it is, the plan file records `fetched_at`, so a later `--resume` searches again. `--from-plan` takes `--resume` too. `--resume` used to be ignored with expansion, and the expanded papers overwrote the seeds' checkpoint.
- `text-fetch fetch` uses the expansion settings in the search config. The expansion flags override them, and `--no-expand` turns expansion off. The settings used are saved in the archive's embedded config, so `--from-tarball` repeats the expansion. They used to be ignored and left out of the archive, so a re-run fetched without expansion.
- Answering `y` after `text-fetch fetch --dry-run` fetches the plan just shown. It used to search and expand again, which took as long as the dry run and could fetch papers the preview didn't list.
- `text-fetch europepmc fetch --expand` keeps the expanded papers' progress in their own checkpoint, and `--resume` resumes it when the repeated expansion lists the same papers. The expanded papers used to overwrite the seeds' checkpoint and start over. This command still downloads the seeds and expands again on `--resume`.
- A fetch that ends with failed papers keeps its checkpoint, so `--resume` retries only the failed and unfinished papers and skips the ones already saved. A paper that succeeds on a retry is no longer listed as failed. The checkpoint used to be deleted once every paper had been tried, even when some failed, so `--resume` started over.
- On Windows, saving a checkpoint a second time no longer fails. The error used to count the paper being processed as failed, every time the checkpoint was saved after the first.
- On Windows, DOI deduplication moves a duplicate even when `_duplicates/` already holds a copy from an earlier run. It used to leave the duplicate in place without a message.
- Sources that share a workspace no longer overwrite or delete each other's checkpoint. An interrupted PMC fetch, for example, used to lose its checkpoint when a Europe PMC fetch finished in the same workspace.
- `text-fetch fetch --expand` fetches every requested source in the order given: Europe PMC with citation expansion and the others without it. DOI deduplication and the manifest now cover all of them. It used to fetch only Europe PMC.
- The `europepmc` source of `text-fetch fetch` passes the NCBI email and API key on, so its full-text downloads work.
- `text-fetch fetch` exits with status 1 when any source fails, not only when a search fails. A failed Europe PMC search during expansion counts as a failed source; it used to look like a search with no results. A failed source also keeps `--tarball-only` from removing the raw files.
- `text-fetch fetch --tarball-only` no longer deletes `seeds` or `expanded` folders in the output directory. No fetch writes them.
- A `text-fetch fetch` command that is rejected for a missing email or a bad option no longer creates the workspace named by `--workspace`.
- Unified fetch honors per-source and global result limits from the search config. An explicit `--max-results` overrides both. Searches with no limit page through all available results, including recent bioRxiv and medRxiv listings and arXiv's API result window.
- PMC applies the requested limit before full-text lookup and reports the number of PMIDs selected out of all PubMed matches. Large searches can retrieve more than 9,999 PMIDs.
- A failed listing page in a bioRxiv, medRxiv, ChemRxiv, or Europe PMC source search now reports an error and preserves the previous workspace update date.
- Preprint fetches use the same filenames in plain output directories and workspaces, including for old-style arXiv IDs and both bioRxiv and medRxiv DOI prefixes. Workspace counts and tarballs now include preprints previously saved under DOI-prefix directories.
- arXiv PDF downloads preserve the full archive name in IDs such as `solv-int/9901001v1`.
- An interrupted write preserves the last saved DOI index and workspace manifest. Opening a workspace with a damaged DOI index now reports the file to restore from backup.
- Europe PMC retries transient gateway errors while searching and expanding citations.
- PMC and Europe PMC count unavailable NCBI full text as skipped. Authentication and server failures still count as errors.
- arXiv searches retry HTTP 429 and server errors with backoff and honor `Retry-After`. A failed search exits nonzero in both fetch commands and preserves the workspace's previous update date.

## [0.3.4] - 2026-11-30

### Added
- Import folders of Markdown, UTF-8 plain text and searchable PDFs with `text-fetch corpus import`.
  The JATS archive preserves short body paragraphs, the corpus-relative filename and physical PDF pages for downstream citations.

## [0.3.3] - 2026-11-19

### Changed
- The laptop release wheel and the `text-fetch --version` command both report 0.3.3.

### Fixed
- **PMC fetches downloaded nothing** - the NCBI ID converter returns `pmid` as an
  integer, so no PMID matched its PMCID and `pmc fetch` (and the `pmc` source of
  `fetch`) reported `pmcids_available: 0`. Records are now matched on the
  `requested-id` echo, with case-insensitive DOI and PMCID matching. The ID
  converter URL is updated to `https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/`
  (the old one redirected there).
- **Lowercase and mixed-case PMCIDs** - `fetch_pmc_xml` stripped the prefix with
  `lstrip("PMC")`, so `pmc123` was sent as `pmc123` and `Pmc123` as `mc123`. One
  `normalize_pmcid()` in `text_fetch.common` now handles every PMCID: any case of
  the `PMC` prefix followed by digits. Invalid IDs (such as `PMCPMC1`) are never
  sent to an API: `europepmc fetch --pmcid` exits with a usage error, and a
  malformed PMCID in Europe PMC results or a plan file skips that one paper (with a
  warning, counted as an error where it is fetched) instead of stopping the run.
  A `--pmcid` that Europe PMC doesn't know is now counted as an error too, and the
  `fetch` summary prints the total error count.
- **Expansion with no usable seeds downloaded unrelated papers** - when a
  `fetch --expand` run's seed search found no seeds with a PMCID, the seed fetch
  received an empty ID list, treated it as "no list given", and searched for every
  open-access article with full text. `fetch_europepmc(pmcids=[])` now fetches
  nothing, and `fetch --from-plan` refuses a plan that lists no valid PMC IDs.
- **Citation expansion found nothing** - Europe PMC answers the
  `/{source}/{id}/citations/{page}/{pageSize}/json` form with 404, so every
  `--expand`, `--expand-citations` and `--expand-references` run reported 0
  expanded papers. Citations and references now use
  `/{source}/{id}/citations?page=&pageSize=&format=json` and page by `hitCount`.
  PMC IDs keep their prefix (`/PMC/PMC123/...`; `/PMC/123/...` finds nothing),
  preprints and other sources are looked up under their own ID (`/PPR/PPR123/...`),
  and `get_full_text_xml` uses `/PMC123/fullTextXML`. A list that fails part way
  (a failed page, or fewer items than `hitCount`) is no longer passed off as
  complete: expansion keeps what arrived, and both `europepmc fetch` and `fetch`
  print how many lists failed to load, including when every list failed.
  `get_all_citations` and `get_all_references` raise `IncompleteListError` (with
  the items read so far) instead of returning a partial list.
- **Seeds counted as expanded papers** - expansion keyed seeds by DOI but citation
  records by PMID, so a seed cited by another seed was counted again as "expanded",
  could use up `--max-expansion` and push out new papers, and was expanded again
  at depth 2. Papers now match on any identifier (DOI, PMCID, PMID or
  `source:id`). Papers dropped by `--max-expansion` are no longer counted as
  duplicates, and no further lists are downloaded once the limit is reached.

### Performance
- **Batch PMCID Lookup** - 6× faster PMCID resolution during citation expansion
  - New `batch_lookup_pmids()` method in `EuropePMCClient`
  - Uses Europe PMC's multi-ID search: `EXT_ID:(id1 OR id2 OR ...)`
  - 252 papers: 8.7s (before: 53s) - 6× improvement
  - Batches up to 50 PMIDs per API call (configurable)
  - Handles duplicates and empty lists gracefully
  - Added 7 unit tests for batch lookup

## [0.3.2] - 2026-01-25

### Added
- **Expansion Plan Persistence** - Save expansion results for later resumption
  - `ExpansionPlan` dataclass for storing expansion analysis results
  - Dry-run automatically saves `.expansion_plan.json` to output directory
  - Plan includes seed PMCIDs, expanded PMCIDs, expansion config, and stats
  - `from_json()` and `to_json()` methods for serialization
  - `save()` method for persisting to output directory
  - `total_papers` property for deduplicated count

- **Resume from Saved Plan** - Skip 45-minute expansion analysis
  - `--from-plan` CLI option to load saved expansion plan
  - Direct fetch without re-running expansion analysis
  - `--max-expansion` can override original plan limit
  - Displays plan summary before proceeding
  - `expansion_plan` parameter added to `unified_fetch()`
  - `_fetch_from_expansion_plan()` function for plan-based fetching

- **Enhanced Dry-Run Report** - Shows plan save location
  - Dry-run report now includes plan file path
  - Shows resume command example for convenience
  - Plan saved to `{output_dir}/.expansion_plan.json`

### Target Workflow
```bash
# Step 1: Run dry-run (saves plan automatically)
text-fetch fetch --config-file ebola.json --sources europepmc \
    --expand --dry-run --out ./output

# [Shows dry-run report, user types 'N']
# Plan saved to: ./output/.expansion_plan.json

# Step 2: Resume from saved plan with adjusted settings
text-fetch fetch --from-plan ./output/.expansion_plan.json \
    --max-expansion 5000 --out ./final_output
```

### Tests
- Added 9 new tests for `ExpansionPlan` dataclass
- Added 2 tests for `unified_fetch()` with `expansion_plan` parameter
- Total test count: 48 in test_fetch.py (all passing)

## [0.3.1] - 2026-01-25

### Added
- **Corpus Comparison** - Compare two corpora to measure overlap and evaluate coverage
  - `text-fetch compare` command for corpus comparison
  - `--reference` / `-r` option for reference corpus path
  - `--candidate` / `-c` option for candidate corpus path
  - `--out` / `-o` option for JSON output path (pretty-print to stdout if omitted)
  - `--ref-label` option for custom reference corpus label
  - `--cand-label` option for custom candidate corpus label
  - `--normalize` flag for cross-ID normalization via Europe PMC (DOI/PMID→PMCID)
  - `--verbose` / `-v` flag for detailed normalization logging
  - `compare.py` module with corpus comparison functions
  - `ComparisonResult` dataclass with computed metrics
  - `compare_corpora()` function for comparing two corpora
  - `detect_id_type()` function for auto-detecting ID types (PMCID, DOI, PMID)
  - `normalize_id()` function for ID normalization
  - `parse_id_list()` function for reading text ID lists
  - `extract_ids_from_tarball()` function for extracting IDs from tarballs
  - `load_corpus_ids()` function for loading IDs from any format
  - `normalize_ids_via_europepmc()` function for cross-ID normalization

### Input Formats
- **text-fetch tarball (`.tar.gz`)** - Extracts IDs from `manifest.json`
  - ID priority: PMCID > DOI > filename parsing
- **Plain text ID list (`.txt`)** - One ID per line
  - Comments with `#` ignored
  - Blank lines ignored

### ID Auto-Detection
- `PMC*` (case-insensitive) → PMCID
- Contains `/` → DOI
- 7+ digits → PMID
- Otherwise → Unknown (logged as warning)

### Metrics
- **Jaccard similarity** - |A ∩ B| / |A ∪ B| (overall similarity)
- **Recall** - |A ∩ B| / |Reference| (fraction of reference found in candidate)
- **Precision** - |A ∩ B| / |Candidate| (fraction of candidate in reference)
- **Reference-only** - IDs in reference but not in candidate
- **Candidate-only** - IDs in candidate but not in reference

### JSON Output Format
```json
{
  "metadata": {
    "text_fetch_version": "0.3.1",
    "timestamp": "2026-01-25T10:30:00Z",
    "normalized": false
  },
  "reference": {
    "label": "Expert (2024)",
    "source": "expert_corpus.txt",
    "count": 312,
    "id_types": {"pmcid": 280, "doi": 30, "pmid": 2}
  },
  "candidate": {...},
  "overlap": {
    "count": 287,
    "jaccard": 0.10,
    "recall": 0.92,
    "precision": 0.10
  },
  "reference_only": ["PMC111111", "PMC222222"],
  "candidate_only": ["PMC333333", "PMC444444"]
}
```

### CLI Examples
```bash
# Basic comparison
text-fetch compare -r expert.txt -c auto_corpus.tar.gz -o result.json

# Pretty-print to stdout
text-fetch compare -r corpus_a.tar.gz -c corpus_b.tar.gz

# With custom labels
text-fetch compare -r old.tar.gz -c new.tar.gz \
  --ref-label "Depth 1" --cand-label "Depth 2"

# With ID normalization (DOI/PMID→PMCID via Europe PMC)
text-fetch compare -r expert_dois.txt -c auto_corpus.tar.gz --normalize
```

### Use Cases
- **Validation** - Compare auto-generated corpus against expert curation
- **Experimentation** - Compare corpora from different expansion methods
- **Quality assurance** - Verify that important papers weren't missed

### Fixed
- **Europe PMC expansion now actually fetches expanded papers** - Previously expansion only wrote a manifest; now it downloads the full-text JATS XML for all expanded papers
- **`--pmcid` seeds now used correctly for expansion** - When `--pmcid` flags are provided, those IDs are used directly as expansion seeds instead of re-running the query
- **Removed arbitrary `--max-expansion` cap** - Default changed from 5000 to 0 (unlimited) since rate limiting already handles API load
- **Tarball ID extraction supports all manifest schemas** - `extract_ids_from_tarball()` now handles `articles`, `per_source`, and `files` manifest formats
- **Europe PMC PMC-source download failure** - Fixed 404 errors when downloading PMC-source articles (`SRC:PMC`). Europe PMC doesn't host full-text XML for PMC articles - they only store metadata. For `source="PMC"` articles, text-fetch now uses NCBI's efetch API to download the actual JATS XML. Requires `--email` option or `NCBI_EMAIL` env var for PMC-source articles.
- **Citation expansion uses correct source for API lookups** - Fixed issue where MED-source articles (with PMCIDs) were queried using PMC endpoint. Now uses article's actual source (MED/PMID for MED-source, PMC/PMCID for PMC-source).
- **PMCID lookup for expanded papers** - Citation/reference API returns minimal metadata without PMCIDs. Now looks up each MED-source paper by PMID to resolve PMCIDs before downloading full-text.
- **Config file support for NCBI credentials** - `--email` and `--api-key` can now be loaded from `text-fetch.toml` (ncbi.email, ncbi.api_key) in addition to CLI options and environment variables.

### Improved
- **Progress reporting clarity** - Completely rewritten CLI output with clear section headers:
  - SEED PAPERS section shows "Query matched: 10 articles / With PMCIDs: 6 / Without PMCIDs: 4"
  - CITATION EXPANSION section separates discovered vs downloadable counts
  - References and citations tracked separately
  - CORPUS SUMMARY with clear totals
- **Timing information** - Added timing breakdown showing:
  - Seed download time
  - Citation expansion time
  - PMCID lookup time (often the bottleneck)
  - Expanded download time
  - Total elapsed time
- **PMC-source citation data warning** - Documented that `SRC:PMC` queries return 0 citations/references because Europe PMC's citation graph primarily indexes MED-source articles

### Tests
- Added 57 new tests for corpus comparison (`test_compare.py`)
- Added 9 tests for ID normalization via Europe PMC
- Added 2 tests for new manifest schema support
- Tests for `detect_id_type()`, `normalize_id()`, `parse_id_list()`
- Tests for `extract_ids_from_tarball()`, `load_corpus_ids()`
- Tests for `compare_corpora()` and `ComparisonResult`
- Tests for `normalize_ids_via_europepmc()`
- CLI integration tests for `text-fetch compare`
- Total test count: 613 (all passing)

## [0.3.0] - 2026-01-25

### Added
- **Europe PMC Citation Expansion** - Build comprehensive corpora by following citation relationships
  - `--expand-references` flag to follow references (papers seeds cite)
  - `--expand-citations` flag to follow citations (papers citing seeds)
  - `--expand` shorthand for both directions
  - `--expansion-depth` option for multi-hop expansion (default: 1)
  - `--max-expansion` safety cap on expanded papers (default: 5000)
  - `--dry-run` mode to preview expansion stats before proceeding
  - `--yes/-y` flag to auto-confirm dry-run prompt
  - `expansion_manifest.json` output with detailed statistics

- **Citation/Reference API Methods** - New `EuropePMCClient` methods
  - `get_citations(source, identifier)` - Get papers citing a paper
  - `get_references(source, identifier)` - Get papers a paper cites
  - `get_all_citations()` - Pagination helper for all citations
  - `get_all_references()` - Pagination helper for all references

- **Expansion Engine** - BFS-based citation graph traversal
  - `expand_papers()` function for citation/reference expansion
  - `ExpansionResult` dataclass for expansion results and metadata
  - DOI-based deduplication across expansion layers
  - Canonical key generation (DOI > PMCID > PMID priority)
  - Best-available ID strategy for API lookups
  - Seed coverage statistics tracking
  - Layer-by-layer expansion tracking

### CLI
```bash
# Expand by following references (papers seeds cite)
text-fetch europepmc fetch --keyword "ebolavirus vaccine" \
  --expand-references --out ./output

# Expand by following citations (papers citing seeds)
text-fetch europepmc fetch --keyword "ebolavirus vaccine" \
  --expand-citations --out ./output

# Both directions
text-fetch europepmc fetch --keyword "ebolavirus vaccine" \
  --expand --out ./output

# Preview expansion (dry-run)
text-fetch europepmc fetch --keyword "ebolavirus vaccine" \
  --expand --dry-run --out ./output

# With custom options
text-fetch europepmc fetch --keyword "ebolavirus vaccine" \
  --expand --expansion-depth 2 --max-expansion 10000 --out ./output
```

### Expansion Manifest
The `expansion_manifest.json` includes:
- `expansion_config` - Options used for expansion
- `seed_coverage` - Statistics about seed paper citation/reference availability
- `expansion_stats` - Total references/citations found, duplicates skipped
- `layers` - Summary of papers at each expansion depth

### Tests
- Added 8 new tests for `expand_papers()` function
- Added 4 tests for citation/reference API methods
- Total test count: 556 (all passing)

### Motivation
Keyword search finds papers that **say** the right words. Citation expansion finds papers that **matter** to a field:
- **References:** Foundational papers (methods, prior work, reviews)
- **Citations:** Recent papers building on your seeds (follow-up studies, applications)

## [0.2.6] - 2026-01-23

### Changed
- **CLI Refactoring** - Split monolithic cli.py (~1,900 lines) into maintainable submodules
  - New `cli/` package structure with 12 focused modules
  - Each module handles a single command group (pdf, pmc, arxiv, etc.)
  - All 534 tests pass unchanged (100% backward compatible)
  - CLI help output and behavior identical to v0.2.5
  - Module structure:
    - `cli/__init__.py` - Main CLI group + config command (~70 lines)
    - `cli/_common.py` - Shared helpers (~70 lines)
    - `cli/pdf.py` - PDF batch commands (~150 lines)
    - `cli/pmc.py` - PMC commands (~500 lines)
    - `cli/arxiv.py` - arXiv commands (~150 lines)
    - `cli/biorxiv.py` - bioRxiv commands (~190 lines)
    - `cli/medrxiv.py` - medRxiv commands (~190 lines)
    - `cli/chemrxiv.py` - ChemRxiv commands (~200 lines)
    - `cli/europepmc.py` - Europe PMC commands (~220 lines)
    - `cli/fetch.py` - Unified fetch command (~270 lines)
    - `cli/workspace.py` - Workspace commands (~440 lines)
    - `cli/tarball.py` - Tarball commands (~220 lines)

### Fixed
- **EuropePMC Checkpoint Fix** - Failed IDs are now properly recorded in checkpoint
  - When `get_full_text_xml()` returns `None`, `mark_failed()` is now called
  - Failed items will be retried on `--resume` (previously they were silently skipped)
  - Checkpoint now correctly tracks both completed and failed IDs

- **Update Mode Error Handling** - Workspace timestamp only advances on successful fetches
  - `update_source_record()` is now only called when `errors == 0`
  - Affects all 5 fetcher modules: europepmc, pmc, biorxiv, arxiv, chemrxiv
  - Prevents `--update` from skipping failed items on subsequent runs

- **Checkpoint Docstring** - Fixed misleading docstring for `should_skip()` method
  - Clarified that only completed papers are skipped (not failed ones)
  - Failed papers are intentionally retried for transient errors

### Tests
- Added 4 new tests for checkpoint/resume bug fixes (`test_europepmc.py`)
  - `test_mark_failed_called_on_fetch_none`
  - `test_checkpoint_contains_failed_ids`
  - `test_update_source_record_not_called_on_errors`
  - `test_update_source_record_called_on_success`

## [0.2.5] - 2026-01-23

### Added
- **Standalone Tarball Command** - Create tarballs from existing JATS files without re-running a fetch
  - `text-fetch tarball create` command for packaging existing files
  - `--xml-dir` option (repeatable) for specifying source directories
  - `--out` option for output tarball path
  - `--csv` option to include metadata CSV in tarball
  - `--recursive` flag for recursive directory scanning
  - `--pattern` option for custom glob patterns (default: `*.xml`)
  - `--include-incomplete` flag to include incomplete/ subdirectories
  - `--validate/--no-validate` toggle for JATS validation (default: validate)
  - `--compression` option for compression type (gz, bz2, none)
  - `find_jats_files()` function for file discovery
  - `validate_and_collect_stats()` function for file validation
  - `create_tarball_from_files()` function for tarball creation
  - `embed_validation_summary()` function for validation metadata

### User Stories Implemented
1. **Post-Processing Tarball** - "I processed 235 PDFs through GROBID but forgot to use `--tarball`. I don't want to re-run the entire batch—just create the tarball from existing files."
2. **Combine Multiple Sources** - "I ran separate fetches to different directories. Now I want to combine them into a single tarball for litkit."
3. **Custom Collection** - "I manually curated a collection of JATS files from various sources. I need to package them with proper provenance metadata."
4. **Exclude Incomplete** - "I want a tarball with only valid files, excluding incomplete ones, without re-processing."

### Output Tarball Structure
```
corpus.tar.gz
├── .text-fetch/
│   ├── provenance.json           # Creation metadata
│   └── validation_summary.json   # Files included/excluded
├── metadata.csv                  # If --csv provided
└── *.jats.xml                   # JATS files (flat structure)
```

### CLI Examples
```bash
# Create tarball from single directory
text-fetch tarball create --xml-dir ./output/valid --out ./corpus.tar.gz

# Combine multiple directories
text-fetch tarball create \
  --xml-dir ./pmc/valid \
  --xml-dir ./europepmc/valid \
  --out ./combined_corpus.tar.gz

# Recursive search with custom pattern
text-fetch tarball create \
  --xml-dir ./output \
  --recursive \
  --pattern "*.jats.xml" \
  --out ./corpus.tar.gz

# Skip validation (faster)
text-fetch tarball create \
  --xml-dir ./output \
  --no-validate \
  --out ./unvalidated.tar.gz
```

### Tests
- Added 21 new tests for tarball command functions
- Total test count: 517 (all passing)

## [0.2.4] - 2026-01-23

### Added
- **Resume & Update for All Sources** - Extended checkpoint/resume and update mode to all sources
  - `--resume` flag on all source fetch commands (biorxiv, medrxiv, arxiv, chemrxiv, pmc)
  - `--update` flag on all source fetch commands
  - `--resume` and `--update` flags on unified `text-fetch fetch` command
  - Per-source checkpoint coordination for multi-source fetches

- **bioRxiv/medRxiv Resume & Update**
  - Resume support with DOI-based checkpoint tracking
  - Update mode using `start_date` parameter
  - Workspace source record updates

- **arXiv Resume & Update**
  - Resume support with arXiv ID tracking
  - Update mode using `submittedDate:[YYYYMMDD TO *]` query syntax
  - Workspace source record updates

- **ChemRxiv Resume & Update**
  - Resume support with item_id tracking
  - Update mode using `date_from` parameter
  - Workspace source record updates

- **PMC Resume & Update**
  - Resume support with PMCID tracking
  - Update mode using PubMed date qualifier `[dp]`
  - Workspace source record updates

- **Unified Fetch Integration**
  - `--resume` flag passes to all source fetches
  - `--update` flag passes to all source fetches
  - Per-source checkpoint files maintained separately

- **Enhanced Workspace Update Command**
  - `text-fetch workspace update` now supports all sources
  - Per-source update summaries (fetched, valid, errors)
  - `--grobid-url`, `--email`, `--api-key` options for source requirements
  - Source-specific error handling (GROBID for arxiv/chemrxiv, email for pmc)

### CLI
- `--resume` flag on biorxiv, medrxiv, arxiv, chemrxiv, pmc fetch commands
- `--update` flag on biorxiv, medrxiv, arxiv, chemrxiv, pmc fetch commands
- `--resume` and `--update` flags on unified `text-fetch fetch` command
- Enhanced `workspace update` with per-source results display

### Tests
- All 496 tests passing

### User Stories Implemented
1. **Resume Any Source** - "My bioRxiv fetch was downloading 300 papers when my laptop went to sleep. I want to resume where I left off."
2. **Update Any Source** - "I built a corpus using arXiv 3 months ago. I want to fetch only papers published since then."
3. **Unified Fetch Resume** - "My multi-source fetch was interrupted. I want to resume from where each source left off."
4. **Complete Workspace Update** - "I have a workspace with papers from 5 sources. I want to update all of them with new papers."

## [0.2.3] - 2026-01-23

### Added
- **Resume Interrupted Fetches** - Continue large fetches after interruption
  - `--resume` flag on `text-fetch europepmc fetch` command
  - `FetchCheckpoint` dataclass for tracking progress (`checkpoint.py`)
  - Checkpoint tracks completed/failed paper IDs
  - Config hash validation to detect changed configs
  - Periodic checkpoint saves (every 10 papers or 30 seconds)
  - Helper functions: `get_checkpoint_path()`, `load_checkpoint_if_exists()`, `clear_checkpoint()`

- **Update Mode for Incremental Corpus Updates** - Fetch only new papers since last fetch
  - `--update` flag on `text-fetch europepmc fetch` command
  - `SourceFetchRecord` dataclass for tracking per-source fetch timestamps
  - `source_records` field in `WorkspaceManifest` for update tracking
  - `update_source_record()` method to record fetch timestamps
  - `get_source_record()` and `get_last_fetch_date()` helpers
  - Automatic date filtering based on last fetch timestamp

- **Workspace Update Command** - Re-run all workspace searches to get new papers
  - `text-fetch workspace update` command
  - `--dry-run` flag to preview what would be fetched
  - `--source` option to update specific source only
  - Shows papers since last fetch per source

### CLI
- `--resume` flag for resuming interrupted Europe PMC fetches
- `--update` flag for incremental updates (requires `--workspace`)
- `--update requires --workspace` validation
- Summary shows "Resumed from: X completed" when resuming

### Tests
- Added 23 new tests for checkpoint system (`test_checkpoint.py`)
- Total test count: 496 (all passing)

### User Stories Implemented
1. **Resume Interrupted Fetch** - "My fetch was downloading 500 papers when my laptop went to sleep. I want to resume where I left off."
2. **Update Existing Corpus** - "I built a corpus 3 months ago. I want to fetch only papers published since then."
3. **Workspace Refresh** - "I have a workspace with 5 searches. I want to re-run all of them to get new papers."

## [0.2.2] - 2026-01-23

### Added
- **PMC OA Incremental Sync** - Maintain local PMC Open Access mirrors with easy updates
  - `text-fetch pmc sync` now dry-run by default (shows what would be downloaded)
  - `--download` flag to actually fetch files
  - `--verify` flag to check local files match expected sizes
  - `text-fetch pmc status` command to show local mirror statistics
  - `text-fetch pmc import` command to register existing .tar.gz files
  - `import_existing()` function for scanning and matching local files to PMC entries
  - `verify_files()` method for file integrity checking
  - `get_status()` method for mirror statistics

### Changed
- `pmc sync` is now dry-run by default - use `--download` to fetch files
- Removed `--update` flag (sync is always incremental when manifest exists)

### Tests
- Added 9 new tests for PMC OA verify, status, and import functionality
- Total test count: 473 (all passing)

### Documentation
- Updated README with PMC OA sync workflow documentation
- Added `pmc status` and `pmc import` command examples
- Added incremental update workflow guide

## [0.2.1] - 2026-01-22

### Added
- **Workspace Integration for All Fetch Commands** - Seamless `--workspace` option for building deduplicated corpora
  - `--workspace` option on `text-fetch europepmc fetch`
  - `--workspace` option on `text-fetch biorxiv fetch`
  - `--workspace` option on `text-fetch medrxiv fetch`
  - `--workspace` option on `text-fetch arxiv fetch`
  - `--workspace` option on `text-fetch chemrxiv fetch`
  - `--workspace` option on `text-fetch pmc fetch`
  - `--workspace` option on `text-fetch fetch` (unified)
  - `--workspace` option on `text-fetch pdf batch`
  - Automatic DOI deduplication across searches
  - Search history recording with statistics
  
- **From-Tarball Reproducibility** - Re-run fetches from existing tarballs
  - `--from-tarball` option on `text-fetch fetch`
  - `extract_search_config_from_tarball()` function in `common.py`
  - Extract and re-use search configuration from embedded provenance

### Enhanced
- `unified_fetch()` now accepts optional `workspace` parameter
- `process_pdf_batch()` now accepts optional `workspace` parameter
- All per-source fetch functions support workspace integration:
  - `fetch_europepmc(workspace=...)`
  - `fetch_biorxiv(workspace=...)`
  - `fetch_medrxiv(workspace=...)`
  - `fetch_arxiv(workspace=...)`
  - `fetch_chemrxiv(workspace=...)`
  - `fetch_pmc(workspace=...)`

### Tests
- Added 7 new tests for from-tarball and PDF batch workspace features
- Total test count: 464 (all passing)

### Documentation
- Updated README with Workflow 5 (Workspace Corpus) CLI examples
- Added Workflow 6 (Reproducible Fetch from Tarball)
- Updated API_REFERENCE.md with workspace parameter documentation

## [0.2.0] - 2026-01-22

### Added
- **Corpus Workspace** - Workspace-based corpus management with cross-search deduplication
  - `text-fetch workspace init` - Initialize new workspace directory
  - `text-fetch workspace status` - Show workspace statistics and search history
  - `text-fetch workspace build` - Create tarball from workspace contents
  - `text-fetch workspace list-searches` - Display all recorded search history
  - `text-fetch workspace clear` - Reset workspace with optional history preservation
  - `Workspace` class for managing corpus directories (`workspace.py`)
  - `DOIIndex` class for fast DOI lookup with case-insensitive comparison
  - `WorkspaceManifest` dataclass for workspace metadata
  - `SearchRecord` dataclass for tracking search history
  - Automatic DOI deduplication across multiple searches
  - Search history tracking with statistics
  - Provenance embedding in built tarballs

### Workspace Features
- **Cross-search deduplication** - Same DOI from different searches stored only once
- **Search history** - Track which searches contributed to the corpus
- **Unified tarball output** - Build final corpus with embedded provenance
- **Flexible clearing** - Clear files while preserving search history

### Workspace Directory Structure
```
workspace/
├── .text-fetch/
│   ├── workspace.json     # Workspace manifest
│   ├── searches/          # Search history
│   │   ├── search_001.json
│   │   └── ...
│   └── doi_index.json     # DOI → location mapping
├── valid/                 # Complete JATS files
├── incomplete/            # Incomplete JATS files
└── manifest.json          # Standard manifest
```

### Tests
- Added 51 new tests for workspace functionality (`test_workspace.py`)
- DOIIndex unit tests (10 tests)
- WorkspaceManifest/SearchRecord tests (5 tests)
- Workspace class tests (22 tests)
- Integration tests (3 tests)
- CLI integration tests (11 tests)

## [0.1.9] - 2026-01-22

### Added
- **Tarball Output for litkit** - Create tarballs directly usable by litkit RAG pipeline
  - `--tarball` flag on all fetch commands (pmc, europepmc, biorxiv, medrxiv, arxiv, chemrxiv)
  - `--tarball-name` option for custom output filename (default: `{source}_corpus.tar.gz`)
  - `--tarball` flag on `text-fetch fetch` unified command
  - `--tarball` flag on `pdf batch` command
  - `create_jats_tarball()` function for creating tarballs from output directories
  - `embed_provenance()` function for embedding provenance data in tarballs
  - `read_tarball_provenance()` function for reading embedded provenance
  - `build_provenance()` helper for constructing provenance metadata
  - Tarballs include `.text-fetch/` directory with:
    - `provenance.json` - fetch metadata (version, timestamp, command, statistics)
    - `search_config.json` - original search configuration (when available)

### Key Features
- **litkit Compatibility** - Tarballs ready for direct use with litkit RAG pipeline
- **Provenance Tracking** - Full reproducibility with embedded search configs
- **Flexible Compression** - Supports gzip (.tar.gz), bzip2 (.tar.bz2), or uncompressed (.tar)

### Tests
- Added 21 new tests for tarball functions (`test_tarball.py`)
- Tests for `create_jats_tarball()`, `embed_provenance()`, `read_tarball_provenance()`, `build_provenance()`

## [0.1.6] - 2026-01-21

### Added
- **Unified Multi-Source Fetch** - Single command to fetch from multiple sources
  - `text-fetch fetch` command with `--config-file` option
  - JSON config with `sources` array and `source_options` per-source config
  - DOI-based deduplication across sources (keeps first by priority)
  - Unified `manifest.json` with per-source statistics
  - `unified_fetch()` orchestrator function (`fetch.py`)
  - `deduplicate_by_doi()` utility function for DOI-based deduplication
  - `SourceOptions` dataclass for per-source configuration
  - `ALL_SOURCES` constant listing available sources

### Enhanced
- Extended `SearchConfig` with multi-source support (`query.py`)
  - `name` and `description` metadata fields
  - `sources` field to specify which sources to search
  - `source_options` for per-source category filters
  - `max_results_per_source` limit (default: 100)
  - `open_access_only` flag (default: True)
  - `deduplicate_by_doi` flag (default: True)
  - `to_europepmc_query()` method for Europe PMC queries
  - `to_biorxiv_params()` method for bioRxiv/medRxiv params
  - `to_chemrxiv_params()` method for ChemRxiv params

### CLI
- `--sources` option to override config sources
- `--no-dedupe` flag to disable deduplication
- Per-source progress bars with source name labels
- Summary showing per-source statistics

### Tests
- Added tests for multi-source SearchConfig extensions
- Added tests for SourceOptions dataclass
- Added tests for DOI-based deduplication
- Added tests for callback wrapper helper

## [0.1.5] - 2026-01-21

### Added
- **Europe PMC Integration** - Fetch articles from Europe PMC with native JATS XML
  - `text-fetch europepmc fetch` command for Europe PMC articles
  - `EuropePMCClient` class for Europe PMC REST API (`europepmc.py`)
  - `EuropePMCArticle` dataclass for article metadata
  - Native JATS XML download (no GROBID required)
  - Lucene query syntax support (`AUTH:`, `TITLE:`, `DOI:`, etc.)
  - Cursor-based pagination for efficient deep queries
  - Search by author (`--author`)
  - Search by keywords (`--keyword`)
  - Date range filtering (`--date-from`, `--date-to`)
  - Raw query support (`--query` for Lucene syntax)
  - PMC ID lookup (`--pmcid`)
  - Open access filtering (`--include-non-oa` to disable)
  - `build_query()` helper for constructing Lucene queries
  - `fetch_europepmc()` orchestrator function
  - ID lookup methods: `get_by_pmcid()`, `get_by_pmid()`, `get_by_doi()`
  - `normalize_pmcid()` utility for ID format normalization

### Key Advantages
- **No GROBID required** - Europe PMC provides native JATS XML
- **Faster pagination** - Cursor-based vs offset-based
- **Simpler query syntax** - Lucene instead of E-utilities
- **European content** - Access to Horizon 2020/Europe funded research

### Tests
- Added 30 new tests for Europe PMC client (`test_europepmc.py`)

## [0.1.4] - 2026-01-21

### Added
- **ChemRxiv Integration** - Fetch preprints from ChemRxiv chemistry server
  - `text-fetch chemrxiv fetch` command for ChemRxiv preprints
  - `ChemrxivClient` class for ChemRxiv public API (`chemrxiv.py`)
  - `ChemrxivArticle` dataclass for article metadata
  - PDF→GROBID→JATS pipeline (ChemRxiv has no native JATS XML)
  - Search by term (`--term` for title/abstract/authors)
  - Date range filtering (`--date-from`, `--date-to`)
  - Category filtering (`--category`)
  - Item ID lookup (`--item-id`)
  - Pagination via skip/limit (automatic iteration)
  - `CHEMRXIV_CATEGORIES` constant (22 categories)
  - `get_category_id()` and `get_category_ids()` helper functions
  - `fetch_chemrxiv()` orchestrator function

### Tests
- Added 25 new tests for ChemRxiv client (`test_chemrxiv.py`)
- Total test count: 277 (all passing)

## [0.1.3] - 2026-01-21

### Added
- **bioRxiv/medRxiv Integration** - Fetch preprints with direct JATS XML download
  - `text-fetch biorxiv fetch` command for bioRxiv preprints
  - `text-fetch medrxiv fetch` command for medRxiv preprints
  - `BiorxivClient` class for api.biorxiv.org API (`biorxiv.py`)
  - `BiorxivArticle` dataclass for article metadata
  - Direct JATS XML download from `jatsxml` field (preferred)
  - PDF→GROBID→JATS fallback when JATS not available
  - Date-based search (`--start-date`, `--end-date`, `--days`)
  - DOI-based lookup (`--doi`)
  - Category filtering (`--category`)
  - Pagination iterator for large result sets
  - `BIORXIV_CATEGORIES` constant (27 categories)
  - `MEDRXIV_CATEGORIES` constant (52 categories)
  - `fetch_biorxiv()` and `fetch_medrxiv()` orchestrator functions

### Tests
- Added 21 new tests for bioRxiv client (`test_biorxiv.py`)
- Total test count: 252 (all passing)

## [0.1.2] - 2026-01-21

### Added
- **arXiv Integration** - Fetch preprints from arXiv via PDF→GROBID→JATS pipeline
  - `text-fetch arxiv fetch` command for searching and downloading preprints
  - `ArxivClient` class with search and download methods (`arxiv.py`)
  - `ArxivArticle` dataclass for article metadata
  - `build_query()` helper for constructing arXiv query syntax
  - `fetch_arxiv()` orchestrator function (search → download → convert → validate)
  - Support for arXiv query syntax (au:, ti:, abs:, all:, cat:)
  - Category-based filtering (e.g., q-bio.MN, cs.AI)
  - Rate limiting (3-second delay per arXiv guidelines)
- **GROBID Client Module** - Extracted and enhanced GROBID integration
  - `GROBIDClient` class with is_available(), process_pdf(), tei_to_jats() methods (`grobid.py`)
  - Combined `pdf_to_jats()` convenience method
  - Configurable timeout and URL
  - Proper error handling and logging
- **Extended SearchConfig** - arXiv support in query builder (`query.py`)
  - New `arxiv_categories` field for category filtering
  - New `to_arxiv_query()` method for arXiv query syntax generation

### Changed
- Extracted GROBID client from `pdf.py` into dedicated `grobid.py` module
- Added `GROBIDClient` to package exports in `__init__.py`

### Tests
- Added 13 new tests for GROBID client (`test_grobid.py`)
- Added 18 new tests for arXiv client (`test_arxiv.py`)
- Total test count: 236 (all passing)

## [0.1.1] - 2026-01-21

### Added
- **PubMed Central Integration** - Full PMC article fetching via E-utilities
  - `text-fetch pmc fetch` command for searching and downloading articles
  - JSON-based search configuration (`SearchConfig` class in `query.py`)
  - Author-based searches (e.g., `"hlavacek ws[au]"`)
  - Keyword and title/abstract searches with `[tiab]` qualifier
  - Date range filtering with `[dp]` qualifier
  - Support for ebola.json-style multi-category keyword configs
- **NCBI E-utilities Infrastructure** (`NCBIClient` class in `ncbi.py`)
  - ESearch for PubMed queries with pagination
  - PMID → PMCID conversion via ID converter API
  - PMC article download via efetch endpoint
  - Rate limiting (3 req/sec without key, 9 req/sec with API key)
  - Retry logic with exponential backoff
- **JATS Validation** (`JATSValidator` class in `pmc.py`)
  - Validates articles for title, abstract, and body content
  - Sorts into `valid/` vs `incomplete/` folders
  - Minimum body character threshold (default: 1000 chars)
  - SHA256 content hashing for deduplication
- **PMC OA Corpus Sync** (`pmc_oa.py`)
  - `text-fetch pmc sync` command for bulk download
  - Incremental updates via manifest tracking
  - Progress reporting and resume support
- **TOML Configuration** (`config.py`)
  - `text-fetch.toml` configuration file support
  - Priority-based resolution: CLI > env vars > config file
  - Settings for NCBI email, API key, and GROBID URL
- **Click-based CLI** (`cli.py`)
  - Unified CLI with subcommands: `pdf`, `pmc fetch`, `pmc sync`, `config`
  - Progress bars for long-running operations
  - Verbose mode with detailed logging

### Changed
- Refactored to package structure (`src/text_fetch/`)
- Extracted shared utilities to `common.py` (RateLimiter, clean, sha1_of_file)
- Improved documentation (ROADMAP.md, ARCHITECTURE.md, DEVELOPER_GUIDE.md)

### Dependencies
- click >= 8.1.0 (new)
- tomli >= 2.0.0 for Python < 3.11 (new)

## [0.1.0] - 2025-01-20

### Added
- Initial release of text-fetch
- PDF to JATS XML conversion pipeline via GROBID
- TEI XML intermediate format with XSLT transformation to JATS
- SHA1-based content-addressable caching for TEI and JATS files
- NCBI E-utilities integration for PMID/PMCID resolution from DOIs
- OCR support via GROBID service
- Unicode normalization using unidecode library
- CSV index generation with bibliographic metadata
- Tar.gz archive creation for downstream processing
- Fallback DOI extraction via pdfminer when GROBID fails
- Rate limiting for external API requests
- Configurable processing options:
  - `--prefer-fulltext` for full document processing
  - `--resolve-ncbi` for PubMed ID resolution
  - `--normalize-unicode` for ASCII conversion
  - `--create-tarball` for archive generation

### Dependencies
- requests >= 2.31.0
- lxml >= 4.9.0
- pdfminer-six >= 20221105
- unidecode >= 1.3.0
- GROBID 0.7.2 (Docker container)
