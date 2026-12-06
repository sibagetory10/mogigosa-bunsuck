"""영어 지문 문법·동사·한정사·부정대명사 정적 어휘 사전."""

from __future__ import annotations

_DETERMINER_SET: frozenset[str] = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "my", "your",
        "his", "her", "its", "our", "their", "some", "any", "no", "each", "every",
    }
)
_STRICT_ATTR_DETERMINERS: frozenset[str] = frozenset(
    {"the", "a", "an", "my", "your", "our", "their", "its", "his", "every"}
)
_REPEATABLE_PREPS: frozenset[str] = frozenset(
    {"from", "to", "in", "on", "of", "with", "for", "by", "at", "into", "as", "about", "through"}
)

_CONTRACTION_ENG_VERBS: frozenset[str] = frozenset(
    {
        "i'm", "it's", "that's", "he's", "she's", "we're", "they're", "you're",
        "there's", "here's", "what's", "who's", "where's", "when's", "why's", "how's",
        "let's", "this's", "ain't",
        "everything's", "nothing's", "something's", "anything's",
    }
)

_ANIMATE_INDEF_S_CONTRACTIONS: frozenset[str] = frozenset(
    {
        "everyone's", "everybody's", "someone's", "somebody's",
        "nobody's", "anyone's", "anybody's",
    }
)

_INDEF_CONTRACTION_FOLLOW_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "not", "never", "always", "still", "already", "just",
        "really", "very", "so", "too", "quite", "rather", "pretty", "almost", "nearly",
        "here", "there", "outside", "inside", "in", "on", "at", "up", "down",
        "back", "away", "home", "near", "around", "over", "off",
        "ready", "fine", "wrong", "right", "perfect", "happy", "sad", "glad",
        "sorry", "proud", "sure", "certain", "safe", "free", "busy", "tired",
        "hungry", "angry", "afraid", "scared", "nervous", "calm", "quiet",
        "sick", "ill", "well", "okay", "ok", "alright", "alive", "dead",
        "awake", "asleep", "alone", "late", "early", "good", "bad", "better",
        "worse", "best", "worst", "able", "unable", "willing", "welcome",
        "open", "closed", "full", "empty", "different", "similar", "equal",
        "fair", "unfair", "true", "false", "clear", "real", "possible",
        "impossible", "available", "responsible", "guilty", "innocent", "eager",
        "curious", "grateful", "thankful", "helpful", "useful", "careful",
        "aware", "unaware", "fond", "capable", "worthy", "eligible", "present",
        "absent", "silent", "nice", "kind", "polite", "rude", "smart", "clever",
        "brave", "honest", "loyal", "generous", "patient", "confident",
        "famous", "popular", "rich", "poor", "young", "old", "tall", "short",
        "strong", "weak", "healthy", "fit", "weird", "strange", "crazy",
        "funny", "serious", "important", "special", "unique", "normal",
        "common", "rare", "lucky", "unlucky", "gone", "done",
    }
)

_BE_VERB_WORDS: frozenset[str] = frozenset(
    {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "i'm", "it's", "that's", "he's", "she's", "we're", "they're", "you're",
        "there's", "here's", "isn't", "aren't", "wasn't", "weren't", "ain't",
    }
)

_UNAMBIGUOUS_PAST_AND_AUX_VERBS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "am", "be", "been", "being",
        "has", "have", "had", "do", "does", "did",
        "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "cannot", "can't", "don't", "doesn't", "didn't", "won't", "wouldn't", "isn't",
        "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't", "couldn't",
        "shouldn't", "mustn't", "mightn't", "needn't", "shan't", "ain't",
        # 명사로 오인되지 않는 불규칙 과거·분사형 및 불변화 불규칙 동사
        "made", "took", "taken", "gave", "given", "showed", "shown", "got", "gotten",
        "went", "gone", "came", "saw", "seen", "knew", "known", "thought", "found",
        "told", "kept", "began", "begun", "ran", "held", "brought", "wrote", "written",
        "sat", "stood", "lost", "paid", "met", "led", "understood", "spoke", "spoken",
        "spent", "grew", "grown", "sent", "built", "fell", "fallen", "meant", "became",
        "drove", "driven", "sought", "said", "put", "shut", "bought", "sold", "won",
        "ate", "eaten", "drank", "drunk", "slept", "woke", "woken", "sang", "sung",
        "swam", "swum", "flew", "flown", "drew", "drawn", "blew", "blown", "threw",
        "thrown", "broke", "broken", "chose", "chosen", "stole", "stolen", "froze",
        "frozen", "wore", "worn", "tore", "torn", "bore", "born", "borne", "swore",
        "sworn", "rode", "ridden", "rose", "risen", "bit", "bitten", "hid", "hidden",
        "slid", "forgot", "forgotten", "forgave", "forgiven", "forbade", "forbidden",
        "caught", "taught", "fought", "heard", "dealt", "dreamt", "burnt", "lent",
        "bent", "shot", "fed", "bled", "bred", "fled", "sped", "crept", "swept",
        "wept", "knelt", "hung", "dug", "stuck", "struck", "swung", "spun", "clung",
        "flung", "stung", "rang", "rung", "sank", "sunk", "shrank", "shrunk", "sprang",
        "sprung", "shone", "laid", "shook", "shaken", "done", "arose", "arisen",
        "awoke", "awoken", "bound", "wound", "overcame", "undertook", "withstood",
        "underwent", "upheld", "withheld", "forecast", "burst", "split", "leapt",
        "dwelt", "strove", "wove", "strode", "misunderstood", "mistook", "mistaken",
        "broadcast", "cast", "rebuilt", "lit", "rewrote", "throve", "dove", "withdrew",
        "overthrew", "outgrew", "slew", "outran", "overran", "stank", "slung", "strung",
        "wrung", "overheard", "repaid", "mislaid", "retold", "beheld", "forsook",
        "overtook", "partook", "retook", "befell", "foresaw", "oversaw", "undid",
        "outdid", "remade", "misled", "trod", "woven",
    }
)

_COMMON_ENG_VERBS: frozenset[str] = _UNAMBIGUOUS_PAST_AND_AUX_VERBS | frozenset(
    {
        "make", "makes", "take", "takes", "give", "gives", "show", "shows", "get", "gets",
        "go", "goes", "come", "comes", "see", "sees", "know", "knows", "think", "thinks",
        "use", "uses", "used", "find", "finds", "tell", "tells", "ask", "asks", "asked",
        "work", "works", "worked", "seem", "seems", "seemed", "feel", "feels", "felt",
        "try", "tries", "tried", "leave", "leaves", "left", "call", "calls", "called",
        "keep", "keeps", "let", "lets", "begin", "begins", "help", "helps", "helped",
        "turn", "turns", "turned", "start", "starts", "started", "play", "plays", "played",
        "run", "runs", "move", "moves", "moved", "like", "likes", "liked",
        "live", "lives", "lived", "believe", "believes", "believed", "hold", "holds",
        "bring", "brings", "happen", "happens", "happened", "write", "writes",
        "provide", "provides", "provided", "sit", "sits", "stand", "stands",
        "lose", "loses", "pay", "pays", "meet", "meets", "include", "includes", "included",
        "continue", "continues", "continued", "learn", "learns", "learned",
        "change", "changes", "changed", "lead", "leads", "understand", "understands",
        "watch", "watches", "watched", "follow", "follows", "followed", "stop", "stops", "stopped",
        "create", "creates", "created", "speak", "speaks", "read", "reads",
        "allow", "allows", "allowed", "add", "adds", "added", "spend", "spends",
        "grow", "grows", "open", "opens", "opened", "offer", "offers", "offered",
        "remember", "remembers", "remembered", "consider", "considers", "considered",
        "appear", "appears", "appeared", "serve", "serves", "served", "send", "sends",
        "expect", "expects", "expected", "build", "builds", "stay", "stays", "stayed",
        "fall", "falls", "reach", "reaches", "reached", "remain", "remains", "remained",
        "suggest", "suggests", "suggested", "raise", "raises", "raised", "pass", "passes", "passed",
        "require", "requires", "required", "report", "reports", "reported",
        "decide", "decides", "decided", "mean", "means", "become", "becomes",
        "cause", "causes", "caused", "enable", "enables", "enabled",
        "reduce", "reduces", "reduced", "increase", "increases", "increased",
        "improve", "improves", "improved", "affect", "affects", "affected",
        "depend", "depends", "depended", "tend", "tends", "tended",
        "fail", "fails", "failed", "exist", "exists", "existed", "occur", "occurs", "occurred",
        "need", "needs", "needed", "want", "wants", "wanted", "aim", "aims", "aimed",
        "reveal", "reveals", "revealed", "explain", "explains", "explained",
        "test", "tests", "tested", "study", "studies", "studied", "form", "forms", "formed",
        "act", "acts", "acted", "shape", "shapes", "shaped", "drive", "drives",
        "link", "links", "linked", "view", "views", "viewed", "note", "notes", "noted",
        "lack", "lacks", "lacked", "face", "faces", "faced", "pose", "poses", "posed",
        "seek", "seeks", "yield", "yields", "yielded", "rely", "relies", "relied",
        "apply", "applies", "applied", "imply", "implies", "implied", "vary", "varies", "varied",
        "adapt", "adapts", "adapted", "adopt", "adopts", "adopted", "alter", "alters", "altered",
        "define", "defines", "defined", "assume", "assumes", "assumed", "argue", "argues", "argued",
        "claim", "claims", "claimed", "state", "states", "stated", "prove", "proves", "proved",
        "focus", "focuses", "focused", "result", "results", "resulted", "share", "shares", "shared",
        "value", "values", "valued", "limit", "limits", "limited", "force", "forces", "forced",
        "place", "places", "placed", "point", "points", "pointed", "refer", "refers", "referred",
        "omit", "omits", "omitted", "emerge", "emerges", "emerged", "revise", "revises", "revised",
        "free", "frees", "freed", "weaken", "weakens", "weakened", "invest", "invests", "invested",
        "emphasize", "emphasizes", "emphasized", "maintain", "maintains", "maintained",
        "produce", "produces", "produced", "develop", "develops", "developed",
        "support", "supports", "supported", "promote", "promotes", "promoted",
        "prevent", "prevents", "prevented", "protect", "protects", "protected",
        "reflect", "reflects", "reflected", "represent", "represents", "represented",
        "determine", "determines", "determined", "influence", "influences", "influenced",
        "encourage", "encourages", "encouraged", "discourage", "discourages", "discouraged",
        "recognize", "recognizes", "recognized", "identify", "identifies", "identified",
        "achieve", "achieves", "achieved", "generate", "generates", "generated",
        "enhance", "enhances", "enhanced", "impair", "impairs", "impaired",
        "alleviate", "alleviates", "alleviated", "contribute", "contributes", "contributed",
        "function", "functions", "functioned", "operate", "operates", "operated",
        "respond", "responds", "responded", "react", "reacts", "reacted",
        "say", "says", "set", "cut", "hit", "hurt", "spread", "cost", "beat", "fit", "quit",
        "buy", "sell", "win", "eat", "drink", "sleep", "wake", "sing", "swim", "fly", "draw",
        "blow", "throw", "break", "choose", "steal", "freeze", "wear", "tear", "bear", "swear",
        "ride", "rise", "bite", "hide", "slide", "forget", "forgive", "forbid", "catch", "teach",
        "fight", "hear", "deal", "dream", "burn", "lend", "bend", "shoot", "feed", "bleed",
        "breed", "flee", "speed", "creep", "sweep", "weep", "kneel", "hang", "dig", "stick",
        "strike", "swing", "spin", "cling", "fling", "sting", "ring", "sink", "shrink", "spring",
        "shine", "lie", "lay", "shake", "arise", "awake", "bind", "wind", "grind", "overcome",
        "undertake", "withstand", "undergo", "uphold", "withhold",
        "talk", "walk", "look", "listen", "love", "hate", "hope", "wish", "fear", "plan",
        "enjoy", "prefer", "avoid", "agree", "disagree", "refuse", "accept", "reject", "admit",
        "ignore", "overlook", "notice", "realize", "imagine", "wonder", "care", "join", "visit",
        "travel", "arrive", "return", "enter", "escape", "survive", "suffer", "struggle", "succeed",
        "manage", "handle", "solve", "treat", "save", "waste", "earn", "borrow", "own", "belong",
        "contain", "consist", "involve", "deserve", "deserves", "matter", "weigh", "measure", "compare",
        "connect", "combine", "divide", "separate", "replace", "remove", "collect", "gather", "store",
        "deliver", "transfer", "transform", "convert", "express", "describe", "mention", "discuss",
        "debate", "confirm", "deny", "doubt", "trust", "blame", "praise", "thank", "apologize",
        "warn", "advise", "persuade", "convince", "remind", "inform", "announce", "declare", "promise",
        "approve", "oppose", "compete", "cooperate", "participate", "perform", "practice", "prepare",
        "organize", "arrange", "design", "invent", "discover", "explore", "examine", "observe",
        "analyze", "evaluate", "judge", "assess", "estimate", "predict", "suppose", "guess",
        "infer", "conclude", "interpret", "translate", "publish", "record", "display",
        "introduce", "launch", "establish", "construct", "destroy", "damage", "harm", "heal",
        "recover", "restore", "preserve", "conserve", "consume", "absorb", "release", "emit",
        "expand", "decline", "decrease", "drop", "shift", "evolve", "disappear", "vanish", "fade",
        "end", "finish", "complete", "lock", "fill", "pour", "mix", "cook", "clean", "wash",
        "paint", "fix", "repair", "pick", "push", "pull", "touch", "check", "count", "carry",
        "lift", "grab", "jump", "climb", "roll", "die", "kill", "welcome", "congratulate",
        "celebrate", "cheer", "hug", "smile", "laugh", "cry", "wait", "submit", "register",
        "contact", "attend", "sign", "embrace", "pursue", "endure", "foster", "nurture", "depict",
        "mimic", "cherish", "trigger", "boost", "spark", "tackle", "address", "grasp", "retain",
        "acquire", "obtain", "gain", "sustain", "convey", "conceal", "distort", "disrupt",
        "undermine", "reinforce", "exhibit", "encounter", "confront", "resolve", "mitigate",
        "hinder", "impede", "inhibit", "restrict", "constrain", "compel", "prompt", "induce",
        "evoke", "provoke", "entail", "embody", "perceive", "discern", "distinguish", "align",
        "comply", "adhere", "strive", "persist", "prevail", "exceed", "surpass", "outweigh",
        "abandon", "forgo", "refrain", "diminish", "thrive", "flourish", "prosper", "erode",
        "corrode", "degrade", "deplete", "exhaust", "overwhelm", "deter", "prohibit", "exclude",
        "neglect", "disregard", "mislead", "deceive", "exploit", "comfort", "soothe", "relieve",
        "fulfill", "inspire", "empower", "permit", "supply", "grant", "reward", "appreciate",
        "admire", "respect", "honor", "resent", "condemn", "defend", "resist", "challenge",
        "protest", "complain", "confess", "acknowledge", "master", "inspect", "detect", "spot",
        "glance", "gaze", "stare", "whisper", "shout", "yell", "scream", "sigh", "breathe",
        "owe", "cite", "confuse", "verify", "ensure", "book", "order", "select", "click",
        "adjust", "object", "copy", "regret", "question", "guard", "invite", "reply", "attach",
        "harvest", "benefit",
    }
) | frozenset(
    {
        "worry", "worries", "worried", "hurry", "hurries", "hurried", "marry", "marries", "married",
        "bury", "buries", "buried", "bother", "bothers", "bothered", "differ", "differs", "differed",
        "wander", "wanders", "wandered", "settle", "settles", "settled", "obey", "obeys", "obeyed",
        "pray", "prays", "prayed", "vote", "votes", "voted", "demand", "demands", "demanded",
        "request", "requests", "requested", "afford", "affords", "afforded", "assist", "assure",
        "attract", "behave", "capture", "cease", "collapse", "commute", "comprehend", "conform",
        "consult", "cope", "correspond", "criticize", "delay", "depart", "deprive", "derive",
        "desire", "devote", "dismiss", "distract", "distribute", "disturb", "divert", "donate",
        "dwell", "employ", "enforce", "engage", "enrich", "enroll", "entertain", "equip",
        "exaggerate", "excel", "exchange", "exert", "extend", "extract", "facilitate", "favor",
        "foresee", "govern", "graduate", "guarantee", "hesitate", "highlight", "hire", "illustrate",
        "imitate", "implement", "impose", "incorporate", "inhabit", "inherit", "initiate", "injure",
        "inquire", "insert", "install", "instruct", "integrate", "intend", "interact", "interfere",
        "interrupt", "intervene", "invade", "investigate", "isolate", "justify", "locate",
        "manipulate", "manufacture", "melt", "memorize", "merge", "migrate", "minimize", "modify",
        "monitor", "motivate", "multiply", "navigate", "negotiate", "notify", "nourish", "occupy",
        "offend", "opt", "originate", "outperform", "oversee", "pause", "perish", "pollute",
        "ponder", "portray", "postpone", "precede", "prescribe", "presume", "pretend", "prioritize",
        "proceed", "prolong", "pronounce", "propose", "punish", "purchase", "qualify", "recall",
        "receive", "recommend", "reconcile", "recruit", "recycle", "refine", "reform", "refute",
        "regain", "regulate", "relate", "relax", "render", "renew", "repeat", "replicate",
        "reproduce", "rescue", "resemble", "reserve", "reside", "resign", "resort", "resume",
        "retire", "retreat", "retrieve", "reverse", "review", "revive", "roam", "ruin", "rush",
        "sacrifice", "satisfy", "scare", "scatter", "schedule", "scrutinize", "search", "seize",
        "sense", "shatter", "shelter", "shield", "simulate", "skip", "slip", "smell", "soar",
        "sort", "spare", "specialize", "speculate", "spell", "spill", "spoil", "sponsor", "squeeze",
        "stabilize", "starve", "steer", "stem", "stimulate", "stir", "strain", "stretch", "stumble",
        "subscribe", "subsidize", "substitute", "succumb", "suffice", "summarize", "supervise",
        "supplement", "suppress", "surge", "surrender", "surround", "survey", "suspect", "suspend",
        "swallow", "swap", "sway", "switch", "symbolize", "sympathize", "tailor", "taste", "tempt",
        "terminate", "terrify", "thrill", "thwart", "tie", "tilt", "tolerate", "trace", "track",
        "trade", "train", "transcend", "transmit", "transport", "trap", "treasure", "tremble",
        "trick", "trim", "triumph", "trouble", "tumble", "tune", "twist", "unify", "unite",
        "unleash", "unlock", "unravel", "unveil", "update", "upgrade", "upset", "urge", "utilize",
        "utter", "validate", "venture", "vibrate", "violate", "visualize", "volunteer", "vow",
        "warrant", "weave", "withdraw", "wither", "witness", "worship", "wrap", "wreck", "wrestle",
        "yearn", "broaden", "broadens", "deepen", "deepens", "widen", "widens", "strengthen",
        "strengthens", "lengthen", "lengthens", "shorten", "shortens", "soften", "softens",
        "harden", "hardens", "sharpen", "sharpens", "brighten", "brightens", "darken", "darkens",
        "frighten", "frightens", "threaten", "threatens", "lessen", "lessens", "worsen", "worsens",
        "heighten", "heightens", "awaken", "awakens", "tighten", "loosen", "flatten", "sweeten",
        "stiffen", "quicken", "thicken", "ripen", "sadden", "gladden", "dampen", "deafen",
        "moisten", "fasten", "hasten", "lighten", "straighten", "toughen", "freshen", "enlighten",
        "embolden", "deaden", "hearten",
    }
)

# Det / Det + Adj 뒤에서 단수 명사·형용사로도 쓰여 동사 판별을 건너뛰어야 하는 동형이의어 원형 동사 집합
_AMBIGUOUS_BASE_VERBS: frozenset[str] = frozenset(
    {
        "act", "address", "aim", "bear", "beat", "bend", "benefit", "bite", "blame", "blow",
        "book", "boost", "bother", "break", "burn", "call", "care", "carry", "cast", "catch",
        "cause", "challenge", "change", "check", "cheer", "claim", "clean", "click", "climb",
        "collapse", "comfort", "complete", "contact", "cook", "copy", "cost", "count", "cry",
        "cut", "damage", "deal", "debate", "decline", "decrease", "delay", "demand", "design",
        "desire", "display", "doubt", "draw", "dream", "drink", "drive", "drop", "encounter",
        "end", "escape", "estimate", "exchange", "exhibit", "face", "fall", "favor", "fear",
        "feed", "feel", "fight", "fill", "find", "finish", "fit", "fix", "fly", "focus", "force",
        "form", "free", "freeze", "gain", "gaze", "glance", "grab", "grant", "grasp", "guarantee",
        "guard", "guess", "handle", "hang", "harm", "harvest", "hate", "help", "hide", "hire",
        "hit", "hold", "honor", "hope", "hug", "hurry", "hurt", "increase", "influence", "judge",
        "jump", "keep", "lack", "laugh", "launch", "lead", "leave", "lie", "lift", "like", "limit",
        "link", "live", "lock", "look", "love", "master", "matter", "mean", "measure", "melt",
        "mention", "mix", "monitor", "move", "need", "note", "object", "offer", "open", "order",
        "paint", "pass", "pause", "pay", "permit", "pick", "place", "plan", "play", "point",
        "pose", "pour", "practice", "praise", "produce", "promise", "prompt", "protest", "pull",
        "purchase", "push", "question", "quit", "raise", "reach", "read", "recall", "record",
        "reform", "refuse", "register", "regret", "release", "repair", "reply", "report",
        "request", "rescue", "reserve", "resort", "respect", "result", "retreat", "return",
        "reverse", "review", "reward", "ride", "ring", "rise", "roll", "ruin", "run", "rush",
        "sacrifice", "scare", "schedule", "search", "sense", "separate", "set", "shake", "shape",
        "share", "shelter", "shield", "shift", "shine", "shoot", "shout", "show", "shut", "sigh",
        "sign", "sink", "skip", "sleep", "slide", "slip", "smell", "smile", "sort", "spare",
        "spark", "speed", "spell", "spill", "spin", "split", "spoil", "sponsor", "spot", "spread",
        "spring", "squeeze", "stand", "stare", "start", "state", "stay", "steer", "stem", "stick",
        "sting", "stir", "stop", "store", "strain", "stretch", "strike", "struggle", "study",
        "stumble", "substitute", "supply", "support", "surge", "surrender", "survey", "suspect",
        "swallow", "swap", "sway", "swear", "sweep", "swim", "swing", "switch", "tackle",
        "tailor", "talk", "taste", "tear", "test", "tie", "tilt", "touch", "trace", "track",
        "trade", "train", "transfer", "transport", "trap", "travel", "treasure", "treat", "trick",
        "trigger", "trim", "triumph", "trouble", "trust", "try", "tumble", "tune", "turn",
        "twist", "update", "upgrade", "upset", "urge", "use", "value", "venture", "view", "visit",
        "volunteer", "vote", "vow", "wait", "wake", "walk", "want", "warrant", "wash", "waste",
        "watch", "wear", "welcome", "whisper", "will", "win", "wind", "wish", "witness", "work",
        "worry", "worship", "wrap", "wreck", "yell", "yield",
    }
)

_COMMON_ADJ_BEFORE_NOUN: frozenset[str] = frozenset(
    {
        "main", "primary", "major", "minor", "careful", "new", "old", "good", "bad",
        "big", "small", "large", "great", "high", "low", "long", "short", "deep",
        "wide", "broad", "quick", "fast", "slow", "early", "late", "recent", "modern",
        "ancient", "simple", "complex", "clear", "strong", "weak", "hard", "soft",
        "true", "false", "real", "full", "whole", "entire", "single", "double",
        "final", "initial", "first", "second", "third", "next", "last", "sudden",
        "gradual", "rapid", "steady", "sharp", "mild", "severe", "strict", "close",
        "direct", "open", "free", "public", "private", "common", "rare", "unique",
        "special", "general", "specific", "local", "global", "social", "human",
        "natural", "physical", "mental", "moral", "legal", "formal", "normal",
        "regular", "proper", "basic", "core", "key", "central", "vital", "crucial",
        "critical", "essential", "important", "significant", "effective", "positive",
        "negative", "active", "passive", "possible", "impossible", "likely",
        "unlikely", "similar", "different", "various", "several", "certain",
        "particular", "individual", "personal", "national", "cultural", "economic",
        "political", "scientific", "academic", "historical", "traditional",
        "original", "average", "standard", "total", "overall", "inner", "outer",
        "upper", "lower", "best", "worst",
    }
)

_PLURAL_PRONOUN_SUBJECTS: frozenset[str] = frozenset({"i", "we", "you", "they"})
_IRREGULAR_PLURAL_SUBJECTS: frozenset[str] = frozenset(
    {
        "people", "children", "men", "women", "police", "staff", "faculty",
        "cattle", "deer", "sheep", "fish", "data", "media", "alumni", "folks",
    }
)
_PREPS_BLOCKING_SUBJECT: frozenset[str] = frozenset(
    {
        "of", "for", "with", "to", "in", "on", "at", "by", "from", "about",
        "between", "among", "against", "without", "through", "into", "toward",
        "towards", "upon", "around", "near", "behind", "before", "after",
        "during", "across", "beyond", "over", "under", "like",
        "throughout", "within", "despite", "inside", "outside", "above", "below",
        "beside", "besides", "beneath", "underneath", "except", "via", "per",
        "versus", "unlike", "alongside", "amid", "amidst", "amongst", "onto",
        "along", "past", "opposite", "aboard", "atop", "concerning",
        "considering", "excluding", "following", "including", "regarding",
        "minus", "plus",
    }
)
_SLOT_ADVERBS: frozenset[str] = frozenset(
    {
        "always", "never", "often", "rarely", "seldom", "sometimes", "usually",
        "frequently", "also", "still", "just", "only", "even", "ever",
        "already", "soon", "now", "here", "there", "all", "both", "each",
        "today", "nowadays",
    }
)
_NON_VERB_AFTER_PLURAL_SUBJ: frozenset[str] = (
    _DETERMINER_SET
    | _REPEATABLE_PREPS
    | _PREPS_BLOCKING_SUBJECT
    | _SLOT_ADVERBS
    | frozenset(
        {
            "and", "or", "but", "nor", "yet", "so", "if", "when", "while", "because",
            "although", "though", "unless", "until", "since", "who", "whom", "whose",
            "which", "what", "where", "why", "how", "than", "not", "very", "quite",
            "rather", "pretty", "too", "more", "most", "less", "least",
            "me", "us", "him", "them", "myself", "ourselves", "yourself",
            "yourselves", "himself", "herself", "itself", "themselves",
            "happy", "sad", "good", "bad", "big", "small", "tall", "short",
            "hot", "cold", "new", "old", "ready", "fine", "wrong", "right",
            "true", "false", "sure", "certain", "able", "unable", "angry",
            "afraid", "glad", "sorry", "proud", "tired", "busy", "empty",
            "full", "rich", "poor", "young", "strong", "weak", "safe",
            "dangerous", "important", "different", "similar", "possible",
            "impossible", "necessary", "available", "helpful", "useful",
            "careful", "beautiful", "wonderful", "famous", "popular", "nervous",
            "jealous", "grateful", "embarrassed", "confident", "calm", "quiet",
            "loud", "fast", "slow", "hard", "easy", "simple", "complex",
            "clear", "bright", "dark", "warm", "cool", "fresh", "ripe",
            "clean", "dirty", "alone", "alive", "dead", "sick", "ill", "well",
            "early", "late", "better", "worse", "best", "worst",
            "yesterday", "tomorrow", "tonight", "forever", "abroad", "home",
            "upstairs", "downstairs", "indoors", "outdoors", "downtown",
            "worldwide", "nationwide", "everywhere", "nowhere", "somewhere", "anywhere",
            "nearby", "ahead", "away", "back", "together", "apart", "off", "out", "up", "down",
            "afterwards", "afterward", "beforehand", "meanwhile", "otherwise",
            "therefore", "however", "moreover", "furthermore", "nevertheless", "nonetheless",
            "instead", "hence", "thus", "thereby", "whereas", "whether",
            "whoever", "whichever", "whatever", "whenever", "wherever", "then",
            "later", "earlier", "else", "alike", "aged", "born", "eligible",
            "present", "absent", "responsible", "involved", "concerned",
            "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "hundred", "thousand", "million", "first", "second", "third", "next", "last",
            "many", "few", "several", "various", "other", "another", "such", "same", "own",
            "much", "enough", "either", "neither", "none",
            "nothing", "something", "anything", "everything",
            "someone", "anyone", "everyone", "nobody", "everybody", "somebody", "anybody",
            "people", "children", "men", "women", "faculty", "cattle", "deer", "sheep",
            "data", "media", "alumni", "folks",
        }
    )
)

_NON_VERB_S_WORDS: frozenset[str] = frozenset(
    {
        "this", "these", "those", "his", "hers", "its", "ours", "theirs", "yours",
        "thus", "less", "plus", "across", "whereas", "perhaps", "always", "sometimes",
        "unless", "regardless", "nevertheless", "process", "progress", "success",
        "access", "business", "analysis", "emphasis", "basis", "crisis", "species", "series",
        "towards", "besides", "often", "several", "various",
        "years", "months", "weeks", "days", "hours", "minutes", "decades", "centuries",
    }
)

_NON_VERB_ING_WORDS: frozenset[str] = frozenset(
    {
        "something", "anything", "everything", "nothing",
        "morning", "evening", "ceiling", "wedding", "sibling",
    }
)
