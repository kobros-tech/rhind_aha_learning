# MDLI submission notes (checked 2026-12-23)

Baseline: `main` at `31b1f99e6c23820796eb3c1fa800e8936dd8daee`.

## Found on official pages
| Item | Source |
|---|---|
| Scope: research articles joining mathematics with data science, ML or AI | https://mdlijournal.org/index.php/mdli/about |
| Code or data repository links may accompany an article, when appropriate | same |
| Diamond open access; authors keep copyright; peer reviewed by independent referees | same |
| Submission through MSP EditFlow | https://mdlijournal.org/index.php/mdli/announcement, https://ef.msp.org/submit/amr_mdli |

The journal has published no issue: https://mdlijournal.org/index.php/mdli/issue/current

## AI-related condition in the submission agreement

Source: https://ef.msp.org/submit_new.php?j=amr_mdli (checked 2026-12-23).

Read directly by the author's review of this branch, not by Claude: the site disallows
automated access. The following is a paraphrase of that review, not a quotation.

- **The condition:** repeatedly submitting work that is outside the journal's scope or
  below scholarly standards may lead to submission restrictions or suspension.
- **The example:** manuscripts generated largely by AI are given as one example of such work.

The condition as described is about repeated submissions. It does not explicitly prohibit
every AI-assisted manuscript, or say that one largely AI-generated submission makes an
author ineligible. It does tie substantial AI generation to the journal's concern about
scholarly standards.

**Unknown:** whether this manuscript is eligible, and what disclosure the editors expect.

**This manuscript:** it states that Claude carried out literature searches, proposed
derivations, wrote the software and tests, analysed the results and drafted the text, under
the author's direction. The AI example may be relevant to it.

**Other journals, not MDLI policy.** Their agreements on the same system have related
wording, which does not show what MDLI's says:
- https://ef.msp.org/submit_new.php?j=impan_ActaArith mentions largely AI-generated
  manuscripts among examples leading to submission limits, asks that AI use be limited to
  non-research tasks as a rule, and requires substantial use to be disclosed.
- https://ef.msp.org/submit_new.php?j=ip_mrl does not accept articles largely written by AI.

## Questions for the editors
Contact: https://mdlijournal.org/index.php/mdli/about/contact

1. Is a manuscript with the AI contribution described above eligible?
2. If so, what must be disclosed, and where?
3. Are there formatting, template or anonymization requirements?

## Formatting requirements: unconfirmed
On the public pages above, Claude found no article types, template, length limit, abstract
or keyword rules, citation style, figure or table rules, title page or affiliation rules,
anonymization, cover letter, declarations, supplementary files or file formats.

## Before submitting
- [ ] Read every condition on the submission form, and correct the paraphrase above if needed.
- [ ] Get the editors' answer on eligibility before submitting.
- [ ] Confirm that the AI-use statement's account of your own checking is true.
- [ ] Archive the result files permanently. The GitHub Actions artifact cited in the
      paper was set to be kept for 90 days.

## Optional form entries (author's choice, not known to be required)
Keywords: Rhind Mathematical Papyrus; false position; Kaczmarz method; normalized
least mean squares; relaxation; history of mathematics.

MSC 2020: 01A16 (Egyptian mathematics); 65F10 (iterative methods for linear systems);
68T05 (learning); 62J05 (linear regression).

## Changes on this branch
None is required by a published MDLI rule. The manuscript changes are presentation
fixes: "Draft" removed from the date, a float barrier before the Discussion, and two
tables no longer stretched to the text width.
