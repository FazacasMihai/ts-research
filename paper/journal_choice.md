# Choice of journal: Data Mining and Knowledge Discovery

The article is written for **Data Mining and Knowledge Discovery** (DAMI),
published by Springer. Reasons:

1. **Standing.** The journal describes itself as "a leading technical journal"
   in its field. Its Journal Impact Factor is 5.5 (2025; 6.7 over five years),
   and it is indexed in the Science Citation Index Expanded, Scopus, DBLP, the
   ACM Digital Library, zbMATH and Mathematical Reviews, among others. Its
   editor-in-chief is Eyke Hüllermeier.
2. **Home of time series classification comparisons.** The large comparison
   of time series classifiers that our related-work chapter builds on,
   "The great time series classification bake off" by Bagnall et al. (vol. 31,
   pp. 606-660, 2017), was published in this journal. Its readers and
   reviewers are therefore the people who work with the UEA archive and with
   the methods we compare. The journal also publishes work on time series with
   missing values (for example, an article on reconstructing industrial time
   series with missing values, December 2026).
3. **Type of contribution.** Besides regular research papers, the journal
   explicitly accepts "papers that report on extensive independent
   experimental comparisons of different competing approaches to a problem
   class". Our article is such a comparison (three continuous-time networks,
   two recurrent networks and three feature families under one protocol),
   with control experiments, a new dataset and the time-unit finding. It also
   matches the criteria for regular papers: a clear research gap, and success
   shown by "a set of experiments that answer clearly formulated research
   questions" (our RQ1-RQ3).
4. **Length.** The guidelines set no page limit. The journal publishes long,
   detailed papers (the bake-off paper above has 55 pages), so the 32 pages of
   this article, with all control experiments and tables, do not need to be
   cut.
5. **Peer review.** Every submission is first checked by the editor-in-chief
   (typically within about two weeks), then reviewed in full, which usually
   takes one to three months. Accepted papers often go through two or three
   rounds of revision.
6. **Cost and access.** The journal is hybrid: articles are published in the
   standard (subscription) way, or open access for an article processing
   charge. The guidelines mention charges only for this optional open access
   and for colour figures in print. Preprints may be posted on arXiv. The code and results
   of the project are public on GitHub, so the work stays freely available
   either way.
7. **Format.** The journal accepts LaTeX and asks for an abstract of 150 to 250
   words and 4 to 6 keywords. The article already meets both (248 words, 6
   keywords).
8. **Language.** It publishes in English, the language of the article.

## Format

The draft follows the journal's rules: citations by name and year, a reference
list in Springer's style with DOIs, a "Statements and Declarations" section
(competing interests, funding, data and code availability), and abbreviations
defined at first use, also in the abstract.

Left for a real submission:

- **Template:** the guidelines recommend (but do not require) the Springer
  Nature LaTeX template; the draft uses the `amsart` class. The journal does
  not ask for the MSC 2010 and ACM CR 1998 lines, but they stay in the draft
  because the lab requires an ACM and AMS classification.
- **Submission type:** submit as a regular paper (not as an application paper,
  since the guidelines say that comparing known algorithms on a new dataset
  alone is not enough for that type).

## Sources (read on 17 December 2026)

- Journal home page (overview, metrics, editor, indexing, latest articles):
  https://link.springer.com/journal/10618
- Submission guidelines (types of papers, review times, abstract, keywords,
  LaTeX, declarations, open access):
  https://link.springer.com/journal/10618/submission-guidelines
- Bagnall et al. (2017), in the bibliography of the article (`bagnall2017bakeoff`).
