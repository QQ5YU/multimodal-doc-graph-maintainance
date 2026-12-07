# Dynamic Multimodal Document Graph Methodology

## 1. Research objective

This project builds a dynamic multimodal document database for document
question answering and graph-based representation learning. A document is
converted into a hierarchical set of components, represented as a layered
graph, and updated when documents or components are added, modified, or
deleted.

The main research contribution is dynamic graph maintenance and local
embedding updates with a Dynamic Graph Convolutional Network (DyGCN). The
document parsing stage supplies stable component identities and spatial,
semantic, and hierarchical relationships for this graph.

The overall state at time \(t\) is:

\[
S_t = (G_t, Z_t, I_t, R_t)
\]

where:

- \(G_t\): layered component graph;
- \(Z_t\): node embeddings;
- \(I_t\): graph maintenance indices;
- \(R_t\): document/component records and provenance.

## 2. Three-stage methodology

### Stage I: Graph state initialization

The initial graph is built from the base document set:

\[
D_t = \{D_t^1, D_t^2, \ldots, D_t^N\}
\]

The processing flow is:

```text
multimodal documents
    -> coarse component parsing
    -> fine-grained component extraction
    -> layered graph construction
    -> maintenance indices and initial embeddings
    -> initial state S_t
```

#### 2.1 Coarse component parsing

The parser first identifies page-level regions using layout detection. For
the MP-DocVQA image dataset, the current coarse parser uses:

1. page images from `original/images`;
2. existing OCR JSON files from `original/ocr`;
3. DocLayout-YOLO for layout regions;
4. OCR-to-layout alignment for text content.

The coarse component types are:

```text
paragraph
table
image
```

Layout detection provides region labels, bounding boxes, and confidence
scores. OCR lines come from a provider selected by the runner: precomputed
dataset OCR files when present, otherwise a locally installed engine from
`parsing.ocr` configuration, cached under its `output_dir`. For DocLayout
inputs the run fails fast when neither source is available.

The normalized document representation is:

```text
ParsedDocument
└── ParsedPage
    └── ParsedComponent (coarse)
```

Each coarse component has a deterministic identifier:

```text
{document_id}_{page_id}_c{index}
```

This identifier is required for later update and delete operations.

#### 2.2 Fine-grained component extraction

Fine extraction is performed under each coarse component using independent
extractors:

```text
coarse component
├── ParagraphFineExtractor
├── TableFineExtractor
└── ImageFineExtractor
```

The dispatcher selects the extractor from the coarse component type. Fine
components are stored as nested children:

```text
coarse component
└── children: fine components
```

Current extraction strategy:

| Coarse type | Fine extraction method | Fine type |
|---|---|---|
| `paragraph` | OCR line alignment plus sentence segmentation | `sentence` |
| `table` | OCR line geometry baseline | `row` |
| `image` | crop plus configurable VLM structured output | `visual_object` |

Fine identifiers are derived from the parent identifier:

```text
{parent_id}_s{index}       # sentence
{parent_id}_r{index}       # row
{parent_id}_o{index}       # visual object
```

For images, the extractor crops the coarse image region, sends the crop to a
configurable VLM provider, validates a structured JSON response, and maps
normalized crop coordinates back to page coordinates. The provider is not
hard-coded; an OpenAI-compatible local endpoint can be used for Ollama and a
Qwen vision-language model.

#### 2.3 Layered graph construction

After component extraction, the hierarchical records are flattened into graph
nodes while preserving parent-child links. The intended graph is:

\[
G_t = (V_t, E_t, \lambda_t, \tau_t)
\]

where:

- \(V_t\): document, coarse-component, and fine-component nodes;
- \(E_t\): graph edges;
- \(\lambda_t\): node labels and component metadata;
- \(\tau_t\): node and edge timestamps or state information.

The initial edge families are:

```text
E_use:     Document -> Coarse component
E_contain: Coarse component -> Fine component
E_intra:   Component <-> Component within the same document
E_inter:   Component -> Component across documents
```

`E_intra` and `E_inter` are component-to-component edges, not only
document-to-document edges. `E_intra` represents same-document co-occurrence
or other explicitly defined internal relations. `E_inter` is directed and
represents an explicit cross-document reference, such as a citation, hyperlink,
or component-level link from one document to another.

The graph therefore contains these node layers:

```text
Document layer
    Document

Coarse layer
    Paragraph / Table / Image

Fine layer
    Sentence / Row / VisualObject
```

Graph construction is intentionally separated from parsing. Parsing creates
stable normalized records; graph construction consumes those records.

#### 2.4 Maintenance indices and embeddings

The graph maintenance layer maintains indices such as:

```text
document_id -> document node
component_id -> component node
parent_id -> children
page_id -> page components
```

Initial embeddings are generated for graph nodes:

\[
Z_t = \operatorname{Index}(Z_t)
\]

The exact encoder and embedding training procedure remain part of the graph
learning implementation, not the document parser.

### Stage II: Change detection

The addition document set is processed against the initialized state:

\[
D_t \leftrightarrow D_{t+1}
\]

Document analysis and component parsing identify changes labelled as:

```text
ADD
UPDATE
DELETE
```

The change detector compares stable document and component identifiers,
component type, text, geometry, hierarchy, and metadata. The resulting change
sets are:

\[
\Delta_t = \{C^+, C^-, C'\}
\]

where:

- \(C^+\): newly added components;
- \(C^-\): deleted components;
- \(C'\): modified components.

Examples:

```text
C+  newly added document, page, or component
C-  removed document, page, or component
C'  changed text, bbox, type, parent, or metadata
```

The addition split is currently generated separately from the base split:

```text
train/base
    -> initial graph state

train/addition
    -> ADD events and future change detection
```

UPDATE and DELETE events will be introduced through controlled document or
component mutations after the initial graph pipeline is stable.

### Stage III: Dynamic graph maintenance

The change sets are applied to the graph:

```text
C+ -> insert nodes and edges
C- -> remove nodes and edges
C' -> modify nodes and edges
```

Only affected nodes and their local neighborhoods need embedding updates:

```text
changed nodes + neighbors
    -> DyGCN local message passing
    -> updated embeddings
```

The maintenance indices are updated at the same time:

\[
I_t \rightarrow I_{t+1}
\]

The resulting state is:

\[
S_{t+1} = (G_{t+1}, Z_{t+1}, I_{t+1}, R_{t+1})
\]

This local update strategy avoids recomputing the entire graph embedding after
every document change.

## 3. Parsing and extraction boundaries

The implementation separates responsibilities as follows:

```text
parsers/
    doclayout/       raw page image -> layout detections
    ocr/             OCR blocks from precomputed JSON or a local engine
    mineru/          PDF -> structured content

extractors/
    dispatcher.py    component type -> extractor
    paragraph.py     paragraph -> sentences
    table.py         table -> rows
    image.py         image -> VLM visual objects
    base.py          shared extractor contracts and geometry helpers
```

Inference input is detected automatically: PDFs go through MinerU, while image
files and image directories go through DocLayout. Every input type runs the
same coarse-to-fine extraction pipeline.

## 4. Dataset processing workflow

The intended workflow is:

```text
dataset manifest
    -> layout detection + OCR alignment (precomputed or local engine)
    -> coarse normalized documents
    -> fine extraction
    -> graph construction
    -> graph initialization or change-set generation
```

All parsed results are stored under a single output root, with one JSON file
per document:

```text
prepared/documents/
└── {document_id}.json
```

Each document JSON holds its pages and, nested under every coarse component,
that component's fine children. Coarse and fine results therefore share one
file, and re-running fine extraction rewrites that file.

The parser also supports resume behavior: an existing document JSON can be
skipped, so an interrupted run does not need to restart from zero.

## 5. Current implementation status

### Implemented

- configuration-driven dataset manifests;
- streaming document output;
- layout detection with DocLayout-YOLO;
- precomputed-OCR reuse with local-engine fallback and caching;
- normalized document schema;
- deterministic component identifiers;
- nested coarse/fine component representation;
- paragraph-to-sentence baseline;
- table-to-row geometry baseline;
- image crop and configurable VLM provider interface;
- VLM structured response validation and coordinate conversion;
- parser resume detection for existing document outputs.
- ADD, UPDATE, and DELETE change-set generation;

### Not yet implemented

- complete layered graph construction;
- graph maintenance indices;
- DyGCN embedding update;
- end-to-end dynamic graph training and evaluation.

## 6. Design principles

1. **Stable identities first**: every graph-relevant component must have a
   deterministic identifier.
2. **Separate parsing from graph learning**: normalized records should be
   reusable by graph construction and fine extraction.
3. **Reuse OCR when available**: prefer precomputed OCR, fall back to a
   configured local engine, and cache its output so runs stay deterministic.
4. **Independent extractors**: paragraph, table, and image extraction should be
   independently testable and replaceable.
5. **Provider-agnostic VLM integration**: model endpoint and model name belong
   in configuration, not in extraction logic.
6. **Resumable processing**: completed documents should not be recomputed after
   an interruption.
7. **Local graph updates**: embedding maintenance should focus on changed
   nodes and their neighborhoods instead of recomputing the entire graph.
