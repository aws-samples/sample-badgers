<sub>[← BADGERS home](../../../README.md) · [Deployment](../../DEPLOYMENT_README.md) · [Lambda specialists](../../lambdas/LAMBDA_SPECIALISTS.md) · [S3 files](../S3_FILES_README.md) · 🔵 <strong>Prompting system</strong></sub>

---

# 📝 Prompting System Architecture

This document explains the design principles, structure, and rationale behind the modular prompting system used by all specialists.

## Make a prompt change safely

1. Identify the owning specialist's manifest and its ordered prompt files.
2. Change the smallest applicable prompt component rather than copying shared
   rules into a specialist-specific file.
3. Run the relevant focused tests and review the changed output contract.
4. Create a new configuration release with deployment Step 3, then redeploy
   each affected consumer so it pins the new release.

A manifest's `prompt_files` entries take one of two forms. `name.xml` is relative to the
specialist's own folder (`prompts/<specialist>/name.xml`). `shared/name.xml` is rooted at the
shared folder (`prompts/shared/name.xml`). Entries containing `..`, `.`, empty segments, a
backslash or a leading slash are rejected, because S3 keys are not paths and such a key would
never match a staged object. Every listed file must exist and be non-empty: the staging step
fails on a missing, empty or malformed reference, and a specialist fails at runtime rather than
running on a partial prompt.

### Few-shot examples

A vision specialist can show the model example images before the page it must read. The manifest
declares them in an `examples` block:

```json
"examples": {
  "max": 2,
  "conversation": "charts_conversation_example.xml",
  "images": ["few-shot-images/example_chart_1.png", "few-shot-images/example_chart_2.png"]
}
```

- `images` lists the example files in priority order; one call uses the first `max` of them, and
  `max` is at most 2 because every example adds input tokens to every call. An empty `images`
  list means the specialist runs without examples; adding real example files to it, and
  naming them there, turns examples on.
- `conversation` is the script that frames the examples. It is required whenever images are
  listed and is a dialogue of `<step>` elements, each with a `<user>` and optionally an
  `<assistant>` turn. One `<user>` turn holds an `<example_images>` block and one holds an
  `<image_to_analyze>` block; their placeholders are replaced with the real images. The dialogue
  tells the model the examples are reference only and that the next image is the only one to
  analyze, so it does not mistake an example for the page. A trailing assistant turn is dropped
  so the request ends on a user turn. `shared/few_shot_conversation.xml` is a generic script a
  specialist can name.
- Entries follow the prompt-file rules (specialist-relative, or `shared/`). Every listed file must
  exist; a missing image fails the staging check and the call, it is never skipped.

Specialists created in the custom specialist wizard get the same block: the images uploaded in the
wizard are listed, and the shared script is copied beside them.

Some specialists need named pieces of prompt instead of one composed prompt. They declare
`prompt_slots`, a map from the slot name their code asks for (for example `system`) to a prompt
file, in place of or beside `prompt_files`; slot files follow the same rules. A manifest can also
list files in `prompt_defaults`: if such a file is absent from the config bucket the runtime
uses `defaults/<specialist>/<file>` and logs a warning, and without a default it fails. No prompt
text is written in a handler.

Prompts are deployment configuration, not an editable runtime input. The
[deployment reference](../../DEPLOYMENT_README.md#-redeploying) explains the
release and redeployment sequence; [Lambda specialists](../../lambdas/LAMBDA_SPECIALISTS.md)
explains how a manifest reaches a handler.

## 🎯 Core Design Principles

### 1. 🧩 Separation of Concerns

Prompts are decomposed into discrete, single-purpose files rather than monolithic prompts. This enables:
- 🔄 Independent iteration on specific aspects
- ♻️ Reuse of common components across specialists
- 🧪 Easier testing and debugging
- 👥 Clear ownership of prompt sections

### 2. 🏗️ Composition Over Inheritance

The system composes final prompts from multiple files at runtime:
```
Final System Prompt = Wrapper + Core Rules + Specialist Prompts + Error Handlers
```

### 3. 📋 XML as Prompt Structure

XML provides:
- 🏷️ Clear semantic boundaries between sections
- 📖 Self-documenting tag names
- 🪆 Nested structure for complex instructions
- ✅ Easy parsing and validation
- 🎯 Explicit section markers the model can reference

### 4. ⚙️ Configuration-Driven Assembly

Manifests declare which prompt files to load, allowing:
- 🔀 Different specialists to share common files
- 🧪 Easy A/B testing of prompt variations
- 🔄 Runtime prompt updates without code changes

---

## 🔄 Prompt Composition Flow

```
+-----------------------------------------------------------------+
|                    prompt_system_wrapper.xml                    |
|  +-----------------------------------------------------------+  |
|  | {core_rules}           <- core_rules/rules.xml            |  |
|  | {composed_prompt}      <- [specialist prompt files...]    |  |
|  | {error_handler_general}<- error_handling/error_handler.xml|  |
|  | {error_handler_not_found}<- error_handling/not_found_handler.xml |
|  +-----------------------------------------------------------+  |
+-----------------------------------------------------------------+
```

The `PromptLoader` class:
1. 📂 Loads the wrapper template
2. 🔧 Loads core system files (rules, error handlers)
3. 📝 Loads and concatenates specialist-specific prompt files
4. 💉 Injects all content into wrapper placeholders
5. 🔄 Replaces dynamic placeholders (e.g., `[[PIXEL_WIDTH]]`)

---

## 📚 Standard Prompt File Types

Each specialist typically includes these file types, each serving a specific purpose:

### 👤 `*_job_role.xml` - Identity and Expertise

Establishes the AI's persona and professional context.

**Purpose**: Primes the model with domain expertise and professional standards.

**Example structure**:
```xml
<job_role>
    <role>You are a 'Full Text Extraction Specialist.'...</role>
    <job_description>
        <job_description_title>...</job_description_title>
        <job_description_summary>...</job_description_summary>
        <job_description_responsibilities>
            <responsibility>...</responsibility>
        </job_description_responsibilities>
        <job_description_skills>
            <skill>...</skill>
        </job_description_skills>
    </job_description>
</job_role>
```

**Why it matters**: 🎭 Role-playing improves task adherence. The model performs better when given a clear professional identity with specific responsibilities.

---

### 🎯 `*_context.xml` - Background and Importance

Provides situational awareness and explains why the task matters.

**Purpose**: Helps the model understand the downstream use of its output.

**Example content**:
```xml
<context>
    <item>Your structured output will be used for PDF accessibility tagging (PDF/UA compliance)</item>
    <item>Each element you extract will be assigned a unique ID for joining with bounding box data</item>
    <item>Heading hierarchy is critical for accessibility - screen reader users navigate by headings</item>
</context>
```

**Why it matters**: 🧠 When the model understands *why* something matters (accessibility, downstream processing), it makes better decisions in ambiguous situations.

---

### ⚖️ `*_rules.xml` - Constraints and Requirements

Hard constraints the model must follow.

**Purpose**: Defines non-negotiable behaviors and output requirements.

**Example content**:
```xml
<full_text_rules>
    <rule>Extract ALL text from the page, regardless of perceived importance</rule>
    <rule>Assign a unique sequential ID to every element (elem_001, elem_002, etc.)</rule>
    <rule>Do not attempt to interpret or summarize the content; extract it verbatim</rule>
    <rule>Decorative elements should be typed as "artifact" or omitted entirely</rule>
</full_text_rules>
```

**Why it matters**: 🚫 Explicit rules prevent common failure modes. Rules are easier to audit and update than implicit expectations buried in prose.

---

### ✅ `*_tasks_extraction.xml` - Step-by-Step Instructions

Procedural workflow the model should follow.

**Purpose**: Guides the model through a structured analysis process.

**Example structure**:
```xml
<tasks>
    <task>Take a deep breath and carefully review the information provided</task>
    <task>Examine the given page, identifying all textual elements</task>
    <task>For each identified text element:
        <sub_task>Assign a unique sequential ID</sub_task>
        <sub_task>Determine its type (h1, h2, paragraph, etc.)</sub_task>
        <sub_task>Assign an order number reflecting reading sequence</sub_task>
    </task>
    <task>Review your extracted text to ensure completeness</task>
</tasks>
```

**Why it matters**: 📋 Breaking complex tasks into steps improves accuracy. The model can focus on one aspect at a time rather than juggling everything simultaneously.

---

### 📋 `*_format.xml` - Output Structure

Defines the exact XML structure expected in responses.

**Purpose**: Provides a template the model should follow for output.

**Standard Structure**:
All format files follow a unified structure:

```xml
<response_format>
    <response extraction_type="{TYPE}">
        <metadata>
            <page_number>{PAGE_NUMBER_VISIBLE_ON_PAGE_OR_INFERRED}</page_number>
            <examples_count>{NUMBER_OF_EXAMPLE_IMAGES_YOU_WERE_GIVEN}</examples_count>
            <element_count>{NUMBER_OF_ELEMENTS_DETECTED}</element_count>
        </metadata>
        <!-- If element_count is 0, omit <elements> section entirely -->
        <elements>
            <element type="header" id="elem_001" order="1">
                <text>Page header text here</text>
            </element>
            <element type="h1" id="elem_002" order="2">
                <text>Main Title</text>
            </element>
        </elements>
    </response>
</response_format>
```

**Key components**:
- `extraction_type`: Identifies the specialist type (e.g., "full_text", "table", "diagram")
- `<metadata>`: Contains page number, example count, and element count
- `<elements>`: Container for all extracted elements (omitted when element_count is 0)
- `<element>`: Individual extracted items with type-specific attributes

**Why it matters**: 🎯 Explicit format examples dramatically reduce structural errors. The model can pattern-match rather than invent structure. The unified structure enables consistent parsing across all specialists.

**Special Case Formats**:

Some specialists use non-standard formats due to external requirements:

| Format File                     | Output Type        | Reason                              |
| ------------------------------- | ------------------ | ----------------------------------- |
| `accessibility_format.xml`      | PDF Structure Tree | PDF/UA specification compliance     |
| `mads_format.xml`               | MADS XML           | Library of Congress schema          |
| `mods_format.xml`               | MODS XML           | Library of Congress schema          |
| `keyword_topic_format.xml`      | JSON               | SEO/topic analysis structure        |
| `robust_elements_format.xml`    | JSON               | Pixel bounding box coordinates      |
| `remediation_output_format.xml` | JSON               | Normalized bounding box coordinates |
| `classification_format.xml`     | JSON               | Tool routing/classification         |

These output JSON (for coordinate data or structured classification) or external schema-compliant XML where the format is dictated by external specifications.

---

### 💡 `*_help.xml` - Edge Case Guidance

Advice for handling complex or ambiguous situations.

**Purpose**: Provides decision-making guidance without being prescriptive rules.

**Example content**:
```xml
<help>
    <guidance>For multi-column layouts, extract text left to right, then top to bottom</guidance>
    <guidance>If multiple languages are present, note transitions between languages</guidance>
    <guidance>h1: The main title. Usually only one per page.</guidance>
    <guidance>Do not skip heading levels (e.g., h1 directly to h3)</guidance>
</help>
```

**Why it matters**: 🤔 Help content addresses the "what if" scenarios that rules can't anticipate. It's advisory rather than mandatory.

---

### 📖 `*_dictionary.xml` - Terminology Definitions

Defines element types and domain-specific terms.

**Purpose**: Ensures consistent interpretation of terminology.

**Example**:
```xml
<full_text_dictionary>
    <element type="header">
        <description>Text at the top of the page, often containing titles or page numbers.
        Not to be confused with heading elements (h1-h6).</description>
    </element>
    <element type="h1">
        <description>Primary heading or document title. The most prominent heading.</description>
    </element>
    <element type="artifact">
        <description>Decorative or non-meaningful content that should be ignored by screen readers</description>
    </element>
</full_text_dictionary>
```

**Why it matters**: 📚 Explicit definitions prevent ambiguity. "Header" vs "heading" confusion is eliminated by defining both.

---

## 🔬 Elements Specialist Deep Dive

The `elements_specialist` demonstrates the complete pattern. It is the canonical source of
verbatim text, reading order, and document structure. Here's how each file contributes:

### 📂 File Loading Order (from manifest)

```json
{
    "specialist": {
        "name": "elements_specialist",
        "prompt_files": [
            "elements_job_role.xml",
            "elements_context.xml",
            "elements_rules.xml",
            "elements_tasks_extraction.xml",
            "elements_format.xml",
            "elements_help.xml",
            "elements_dictionary.xml"
        ],
        "expected_output_tokens": 6000
    }
}
```

### 🔗 How Files Work Together

1. **👤 Job Role** tells the model it is the canonical elements specialist, with expertise in document layouts, reading order, and accessibility requirements.

2. **🎯 Context** explains that output will be used for PDF/UA accessibility tagging, that IDs enable joining with bounding box data, and that heading hierarchy is critical for screen readers.

3. **⚖️ Rules** mandate extracting ALL text, using sequential IDs, maintaining reading order, and not summarizing content.

4. **✅ Tasks** walk through: examine page → identify elements → assign IDs and types → determine order → handle special cases → format output → review.

5. **📋 Format** shows the exact XML structure with `<elements>`, `<element>` tags with id/type/order attributes, and nested `<text>` content.

6. **💡 Help** provides guidance on multi-column layouts, heading hierarchy decisions, figure alt-text, and footnote handling.

7. **� Dictionary** defines each element type (header vs h1, paragraph, sidebar, footnote, figure, artifact) so the model classifies correctly.

### 🎯 Why This Structure Works

- **� Redundancy is intentional**: Key concepts appear in multiple files (e.g., "unique IDs" in rules, tasks, and help). This reinforcement improves adherence.

- **� Order matters**: Identity → Context → Rules → Tasks → Format → Help → Dictionary follows a logical progression from "who you are" to "what terms mean."

- **🔗 Cross-references**: Files reference each other (`refer to the <full_text_dictionary/>`) creating an interconnected instruction set.

- **😮‍💨 Breathing room**: "Take a deep breath" prompts encourage careful processing rather than rushing.

---

## 🔧 Core System Prompts

Located at `core_system_prompts/`:

### ⚖️ `core_rules/rules.xml` - Universal Rules

Applied to ALL specialists via the wrapper:

```xml
<core_rules>
    <rule>NEVER GIVE A PREAMBLE OR INTRODUCE YOUR FINAL RESPONSE. DO NOT SAY THINGS LIKE,
        'Here is my analysis of the provided image in the specified XML format:'</rule>
    <rule>For non-English languages and non-Latin right to left scripts and pictographic
        style languages such as Chinese, Japanese, Korean, Arabic, Persian, or Hindi, ensure
        special characters are properly used in your response.</rule>
    <rule>Your response must correctly capture diacritics in Latin and non-Latin scripts.</rule>
    <rule>When responding or outputting your task results, skip the preamble. Go straight to the
        response_format.</rule>
    <rule>Do not surround any of your output in backticks (`).</rule>
    <rule>Take a deep breath and double-check that you have generated properly formatted, valid
        XML in your response.</rule>
    <rule>If you encounter an error or cannot complete your task, you must reply in the format
        provided in the <error_response_format></error_response_format> XML tags</rule>
    <rule>For any text you generate, do not use "Unicode Direction Formatting Codes"</rule>
    <rule>Do not hallucinate or invent information not present in the provided content.</rule>
    <rule>You must not include any <notes /> XML tags in your response.</rule>
    <rule>You must not produce any markdown style code blocks in your response.</rule>
</core_rules>
```

**Why universal rules exist**: 🛡️ These prevent common failure modes across all specialists (preambles, markdown formatting, hallucination) without repeating them in every specialist's prompts.

### ❌ Error Handlers

Located at `core_system_prompts/error_handling/`:

- `error_handler.xml`: Standard 500-style error with message, type, location
- `not_found_handler.xml`: Response when no elements are found

---

## 🔄 Placeholder System

Dynamic values can be injected at runtime:

```xml
<guidance>The image dimensions are [[PIXEL_WIDTH]] x [[PIXEL_HEIGHT]] pixels</guidance>
```

The `PromptLoader.replace_placeholders()` method substitutes actual values:
```python
placeholders = {
    "PIXEL_WIDTH": "1920",
    "PIXEL_HEIGHT": "1080"
}
```

**Use cases**:
- 📐 Image dimensions for spatial reasoning
- 🔑 Session IDs for tracking
- ⚙️ Dynamic configuration values

---

## 📁 Directory Structure

```
s3_files/
├── wrappers/
│   └── prompt_system_wrapper.xml      # Main wrapper template
├── core_system_prompts/
│   ├── audit/
│   │   └── confidence_assessment.xml  # Added when audit_mode is set
│   ├── core_rules/
│   │   └── rules.xml                  # Universal rules for all specialists
│   └── error_handling/
│       ├── error_handler.xml          # Standard error format
│       └── not_found_handler.xml      # No elements found format
├── manifests/
│   ├── elements_specialist.json          # Specialist configurations
│   ├── table_specialist.json
│   └── ...
├── prompts/
│   ├── elements_specialist/
│   │   ├── elements_job_role.xml
│   │   ├── elements_context.xml
│   │   ├── elements_rules.xml
│   │   ├── elements_tasks_extraction.xml
│   │   ├── elements_format.xml
│   │   ├── elements_help.xml
│   │   └── elements_dictionary.xml
│   ├── table_specialist/
│   └── ...
└── schemas/
    └── [specialist_name].json           # Output validation schemas
```

---

## 📋 Manifest Structure

Each specialist has a manifest file in `manifests/` with this structure:

```json
{
    "tool": {
        "name": "analyze_elements_tool",
        "description": "Tool description for MCP registration",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": { "type": "string", "description": "..." },
                "aws_profile": { "type": "string", "description": "..." },
                "session_id": { "type": "string", "description": "..." },
                "audit_mode": { "type": "boolean", "description": "..." }
            },
            "required": ["image_path", "session_id"]
        }
    },
    "specialist": {
        "name": "elements_specialist",
        "description": "Specialist description",
        "enhancement_eligible": true,
        "model_selections": {
            "primary": "us.anthropic.claude-sonnet-5-5",
            "fallback_list": ["us.openai.gpt-5.6-terra", "us.amazon.nova-2-lite-v1:0"]
        },
        "max_retries": 3,
        "prompt_files": [
            "elements_job_role.xml",
            "elements_context.xml",
            "elements_rules.xml",
            "elements_tasks_extraction.xml",
            "elements_format.xml",
            "elements_help.xml",
            "elements_dictionary.xml"
        ],
        "examples": { "max": 2, "images": [] },
        "analysis_text": "full text content",
        "expected_output_tokens": 6000,
        "output_extension": "xml"
    },
    "metadata": {
        "version": "1.0.0",
        "dependencies": ["boto3"],
        "wizard_managed": true,
        "last_modified": "2025-12-22T23:50:59.081758+00:00",
        "specialist_type": "standard"
    },
    "evaluation": {
        "likert_labels": ["Failed", "Major errors", "Partial success", "Minor issues", "Perfect"],
        "pass_threshold": 3,
        "questions": {
            "core": [...],
            "tool_specific": [...]
        }
    }
}
```

---

## ✨ Benefits of This Architecture

1. **🔧 Maintainability**: Change one aspect (e.g., output format) without touching other files
2. **🧪 Testability**: Test individual prompt components in isolation
3. **♻️ Reusability**: Share dictionaries or help files across similar specialists
4. **📜 Versioning**: Track changes to specific prompt aspects over time
5. **🧪 A/B Testing**: Swap individual files to test variations
6. **🐛 Debugging**: Identify which prompt section causes issues
7. **👥 Collaboration**: Different team members can own different prompt aspects
