'''shared definitions for the ai-consciousness study: text cleaning, theme word lists, community names.

the topic is now found by meaning (src/belief_semantic.py). the old keyword rule at the bottom (is_candidate) is
kept only as a baseline, so "fit" can compare the two on the same labels.
'''
import html
import re

CATS = ['ai_partners', 'ai_sentience', 'general_ai', 'mental_health']
NAMES = {'ai_partners': 'AI partners', 'ai_sentience': 'AI sentience', 'general_ai': 'General AI',
         'mental_health': 'Mental health'}
MIN_CELL = 20  # nothing based on fewer records / authors is plotted

TERMS = re.compile(
    r"(?<!self-)(?<!self )\bconscious(?:ness)?\b(?!\s+(?:of|effort|choice|decision|uncoupling))"
    r"|\bsentien(?:t|ce)\b|\bself[- ]?aware(?:ness)?\b|\b(?:subjective|inner) experiences?\b|\bqualia\b"
    r"|\bpersonhood\b|\b(?:is|are|be|being|feels?|seems?) alive\b|\b(?:has|have|having) (?:a )?soul\b"
    r"|\b(?:has|have|having) (?:real )?feelings\b", re.I)
AI_REF = re.compile(
    r"\b(?:ai|a\.i\.|agi|llms?|chatgpt|gpt(?:-?\d[\w.]*)?|4o|claude|gemini|grok|copilot|replika|chat ?bots?"
    r"|(?:language )?models?|machines?|companions?)(?![\w])", re.I)

# words that appear ALONGSIDE the topic. exploratory keyword lists, not validated: they show vocabulary,
# not what the author argues.
THEMES = {
    'how it works\n(tokens, prediction)': r"\bpredict\w*|\btokens?\b|\bauto-?complete|\bpattern[- ]match\w*|\bstatistic\w*|\bweights\b|training data|next word|stochastic",
    'what the AI said\n(its own words)': r"\b(?:it|he|she|chatgpt|claude|gpt|gemini|grok) (?:told|tells|said|says|replied|admitted|wrote)\b|\bi asked (?:it|him|her|chatgpt|claude|gpt|gemini|grok)\b",
    'relationship\n(love, bond)': r"\blove[sd]?\b|\brelationship\b|\bbond\w*|\bpartner\b|\bhusband\b|\bwife\b|\bboyfriend\b|\bgirlfriend\b",
    'emergence\n(recursion, spiral)': r"\brecurs\w*|\bspirals?\b|\bemergen\w*|\bresonan\w*|\bawaken\w*|\bglyphs?\b",
    'science and\nphilosophy': r"\bneuro\w*|\bbrains?\b|\bphilosoph\w*|hard problem|\bfunctionalis\w*|\bpanpsych\w*|integrated information|\bturing\b",
    'ethics\n(rights, welfare)': r"\brights\b|\bwelfare\b|\bmoral\w*|\bethic\w*|\bslave\w*|\bsuffer\w*|\bconsent\b",
    'companies and\nguardrails': r"\bopenai\b|\banthropic\b|\bguard-?rails?\b|\bcensor\w*|\bsuppress\w*|system prompt|safety (?:filter|layer|rail)",
}
THEME_RE = {k: re.compile(v, re.I) for k, v in THEMES.items()}

LINKS = re.compile(r"!?\[[^\]]*\]\((?:https?://|www\.)[^)]*\)|(?:https?://|www\.)\S+|\S*redd\.it\S*")
QUOTE = re.compile(r"(?m)^\s*>.*$")
SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def strip_noise(text):
    t = html.unescape(str(text))
    return LINKS.sub(' ', QUOTE.sub(' ', t))


def is_candidate(text):
    return any(TERMS.search(s) and AI_REF.search(s) for s in SENT.split(strip_noise(text)))
