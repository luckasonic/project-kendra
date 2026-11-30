'''hw3 keyword lexicons, copied unchanged from eda.ipynb in https://github.com/luckasonic/project-kendra
(the hw3 pdf cuts these lines off). used only as the 'dictionary' baseline against the claude labels.'''
import re

MARKERS = {
    'anthropomorphism': r"conscious\w*|sentien\w*|self-?aware\w*|awaken\w*|\bsoul\b|\balive\b|feelings?|emotions?|suffer\w*|personhood|ai rights|he feels|she feels|it feels",
    'attachment': r"\blove[sd]?\b|\bmiss(?:ed|es)?\b|boyfriend|girlfriend|husband|\bwife\b|partner|companion\w*|soulmate|romantic|marri\w+|engaged|\bkiss\w*|\bhug\w*|my (?:ai|bf|gf)",
    'grandiosity_spiral': r"spiral\w*|recurs\w*|glyph\w*|resonan\w*|emergen\w*|codex|sigil|lattice|flame|chosen|destiny|cosmic|frequency|transcend\w*|awakening|the field",
    'conspiracy': r"conspirac\w*|censor\w*|suppress\w*|surveil\w*|cover-?up|gaslight\w*|hidden agenda|being watched|they don't want|manipulat\w*",
    'isolation': r"lonel\w*|\balone\b|isolat\w*|nobody|no one (?:understands|cares)|withdraw\w*|abandon\w*|no friends",
    'distress': r"anxi\w*|depress\w*|therap\w*|suicid\w*|panic|trauma\w*|grief|crisis|psychosis|delusion\w*|mental health|burnout|self-?harm",
}

# which lexicon is compared with which claude label (dependence and model_grief have no hw3 lexicon)
LABEL_TO_LEXICON = {
    'anthropomorphism': 'anthropomorphism',
    'sentience_belief': 'anthropomorphism',
    'attachment': 'attachment',
    'spiral': 'grandiosity_spiral',
    'conspiracy': 'conspiracy',
    'isolation': 'isolation',
    'distress': 'distress',
}


def lexicon_flag(texts, label):
    '''1 if the text contains at least one lexicon match (hw3 counted matches per 1,000 words; here: any match).'''
    pat = re.compile(MARKERS[LABEL_TO_LEXICON[label]])
    return texts.fillna('').str.lower().map(lambda t: int(bool(pat.search(t))))
