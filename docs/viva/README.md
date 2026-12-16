# Viva preparation guide

Open [index.html](index.html) in a browser from a full repository checkout.
GitHub displays the HTML source; download or clone the repository to use the
interactive guide. No server, package installation or internet access is needed.

The expanded guide includes:

- 127 questions, with topic filters, text search and expandable answers.
- 25 extended answers with a short response, explanation, likely follow-up,
  claim boundary and links to project evidence.
- The existing map viewer and HMM teaching playground.
- A walkthrough of all five paper figures and seven result/setup tables.
- Seven worked examples for board explanations.
- Preparation for Adithya (M1), Soham (M2), Minseong (M3), and the shared system.
- A 20-minute mock viva and a proposed three-stage demo narrative.
- A print button that expands all answers before printing or saving as PDF.

The map data and teaching widgets are embedded. The four experimental figure
images and source links use relative paths into the repository. Keep the full
checkout for offline access to those assets; the architecture figure is explained
with a link to its TikZ source in the paper.

## Evidence and maintenance

Expanded on November 29, 2026 from the local November 27 guide. Technical evidence
is based on the paper and project source at `7d4a94e`, together with the frozen
study artifacts referenced inline. Worked numerical examples are illustrative,
not new experimental results. The recorded 413-test result belongs to the Drop 10
acceptance record, not to a fresh regression performed while editing this guide.

The guide distinguishes benchmark layouts from synthetic congestion, filtering
from parameter learning, and measured findings from possible explanations. It
also distinguishes the JavaScript teaching widgets from the actual Python
simulation. The [presentation demo](../presentation_demo.md) now runs the real
Python stack and exports a recorded replay; the presenting team still needs
to rehearse it on their laptop. Use the [timed plan](../presentation_plan.md)
for the 15-minute rehearsal, 10-minute talk and Q&A practice.

Edit `index.html` as the canonical guide. When paper results or code change,
recheck its answers, figures, examples and source links. The numerical checker
for the paper does not automatically validate all prose and numbers in this guide.

The original temporary guide was excluded by `tmp/` in `.gitignore`. This copy
lives in `docs/viva/` so it can be versioned and included in the project package.
