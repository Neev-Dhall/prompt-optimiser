"""Target-model profiles: the rules the optimiser applies for each model family.

Rules are condensed from the vendors' own prompting guides (Anthropic, OpenAI,
Google), read on 2026-12-26. They are vendor recommendations, not measured
guarantees; re-check them when a new model generation ships.
"""

UNIVERSAL = [
    "State the task, the audience or purpose, the output format, length and constraints explicitly.",
    "Keep the reason for a constraint when the person gave one, so the model can generalise from it. Never invent a reason.",
    "Say what to do rather than what not to do.",
    "Use numbered steps only when order or completeness matters.",
    "Separate instructions from pasted material (documents, data, code) with clear delimiters.",
    "Define ambiguous terms. Ask explicitly for anything beyond the literal request.",
    "Include examples only if the user supplied them or the output format is hard to describe; keep their formatting identical.",
    "Give success criteria: what a good answer contains and what would count as a miss.",
    "Avoid shouting (CRITICAL, MUST, ALL CAPS); plain statements work better on current models.",
]

CLAUDE = [
    "Structure longer prompts with XML tags such as <context>, <instructions>, <input>; use consistent, descriptive names.",
    "Put long documents at the top, each in <document> tags, and the question or instructions after them.",
    "For long-document tasks, ask Claude to quote the relevant passages first, then answer from them.",
    "Give a one-sentence role when it sharpens tone or expertise.",
    "Match the prompt's own style to the wanted output: prose in, prose out; avoid Markdown in the prompt if Markdown is unwanted.",
    "Do not ask for step-by-step reasoning in the answer: these models think on their own. Prefer 'think this through carefully' over a hand-written plan.",
    "Claude follows instructions precisely: 'suggest changes' gets suggestions, 'make the changes' gets edits. Phrase the verb to match the wanted action.",
    "Do not rely on prefilling the assistant turn; ask for the format directly or use structured outputs.",
]

GPT = [
    "Use Markdown headings and lists to mark sections, and XML tags to delimit pasted material.",
    "For a system or developer message, order the sections Identity, Instructions, Examples, Context.",
    "Put reusable instructions first and the changing input last.",
]

GPT_REASONING = GPT + [
    "This is a reasoning model: give the goal and the success criteria and trust it with the details; keep the prompt brief and direct.",
    "Do not add 'think step by step' or ask it to explain its reasoning; it reasons internally.",
    "Try without examples first; add a few only for complex output requirements.",
    "State hard constraints explicitly (budget, scope, things to leave untouched).",
]

GPT_GENERAL = GPT + [
    "Give explicit, complete instructions for the output you want, as you would brief a capable junior colleague.",
    "For agent or coding use: tell it to resolve the whole request before stopping, and which tests or checks to run.",
]

GEMINI = [
    "Be precise and direct; avoid unnecessary or overly persuasive language.",
    "Use either XML-style tags or Markdown headings to separate parts, and use one format consistently within the prompt.",
    "Put persona, critical constraints and output format at the very start (or in the system instruction).",
    "Put large context first and the question last, bridged with a phrase such as 'Based on the information above'.",
    "Gemini answers directly and briefly by default; ask explicitly for a detailed or conversational answer if wanted.",
    "Do not ask it to outline its reasoning in the response; these models think internally.",
    "A short example of the wanted output is welcome when format matters; keep example formatting consistent.",
]

GENERIC = [
    "Keep the prompt self-contained: smaller and open-weight models infer less, so spell out format and constraints.",
    "Use simple Markdown headings or plain labelled sections; avoid deep nesting.",
    "A single short example of the wanted output usually helps with format.",
    "If the task needs multi-step reasoning and the model has no built-in thinking mode, ask it to reason first and then give the final answer under a clear label.",
]

# id -> (label, vendor group, family rules, model-specific notes)
TARGETS = {
    "claude-fable-5-2": ("Claude Fable 5.2", "Anthropic Claude", CLAUDE, [
        "On long multi-step tasks, say explicitly that the whole task should be finished before stopping.",
        "For coding, keep whatever the person said about what may or may not be changed. Do not add a permission or a restriction they did not give.",
    ]),
    "claude-opus-5-6": ("Claude Opus 5.6", "Anthropic Claude", CLAUDE, [
        "Ask for full detail explicitly when you want a long written deliverable; give a word limit when you want a short one.",
        "For research-style tasks, state the scope so it does not read more than the task needs.",
    ]),
    "claude-sonnet-5-6": ("Claude Sonnet 5.6", "Anthropic Claude", CLAUDE, [
        "Formatting instructions are followed very closely; state exactly the formatting wanted and no more.",
        "Say whether it should ask questions or proceed, and whether unrequested changes are welcome.",
    ]),
    "claude-haiku-5-5": ("Claude Haiku 5.5", "Anthropic Claude", CLAUDE, [
        "Keep the prompt compact and unambiguous; give today's date if the task involves search or recency.",
        "For coding, ask it to verify its change before reporting it done.",
    ]),
    "claude-opus-4-8": ("Claude Opus 4.8", "Anthropic Claude", CLAUDE, [
        "It interprets prompts literally and does not generalise an instruction from one item to another; list every item the instruction applies to.",
        "Response length follows its estimate of task complexity; state the wanted length.",
    ]),
    "claude-other": ("Other Claude model", "Anthropic Claude", CLAUDE, []),
    "gpt-6-3-astra": ("GPT-6.3 Astra", "OpenAI", GPT_REASONING, [
        "For long agentic tasks, ask it to plan the work from start to finish and explain major tool calls.",
    ]),
    "gpt-6-2-sol": ("GPT-6.2 Sol", "OpenAI", GPT_GENERAL, []),
    "gpt-6-1-terra": ("GPT-6.1 Terra", "OpenAI", GPT_GENERAL, []),
    "gpt-6-luna": ("GPT-6 Luna", "OpenAI", GPT_GENERAL, [
        "An efficient model for focused tasks: keep to one clear task per prompt.",
    ]),
    "chatgpt": ("ChatGPT (app)", "OpenAI", GPT_GENERAL, [
        "Written for a chat window: one self-contained message, no API parameters.",
    ]),
    "openai-reasoning-other": ("Other OpenAI reasoning model", "OpenAI", GPT_REASONING, []),
    "openai-other": ("Other GPT model", "OpenAI", GPT_GENERAL, []),
    "gemini-4": ("Gemini 4", "Google Gemini", GEMINI, [
        "Do not suggest temperature, top_p or top_k settings; this model ignores custom values.",
    ]),
    "gemini-3-8-flash": ("Gemini 3.8 Flash", "Google Gemini", GEMINI, [
        "Do not suggest temperature, top_p or top_k settings; this model ignores custom values.",
    ]),
    "gemini-other": ("Other Gemini model", "Google Gemini", GEMINI, []),
    "open-weight": ("Open-weight model (Llama, Mistral, DeepSeek, gpt-oss)", "Other", GENERIC, []),
    "generic": ("Any other model", "Other", GENERIC, []),
}

USE_CASES = {
    "chat": "a single message pasted into a chat window. Produce one self-contained prompt and no system prompt.",
    "system": "a system prompt (developer message) for an application, reused across many user inputs. Produce a system prompt, and mark where the per-request input goes.",
    "agent": "a task brief for a coding or tool-using agent. Cover the goal, scope and what must not be touched, how to verify the work, and when to stop or ask. The agent already has the code and its tools, so do not add a placeholder for pasting code.",
}


def target_list():
    return [{"id": k, "label": v[0], "group": v[1]} for k, v in TARGETS.items()]


def rules_for(target_id: str) -> tuple[str, list[str]]:
    label, _group, family, specific = TARGETS[target_id]
    return label, UNIVERSAL + family + specific
