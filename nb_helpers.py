"""Pomožne funkcije za gradnjo notebooka."""
import importlib


def md(text: str) -> dict:
    return {"type": "markdown", "src": text}


def code(text: str) -> dict:
    return {"type": "code", "src": text}


def interp(tag: str) -> dict:
    """Markdown celica z interpretacijo; besedilo je v interpretations.py (dict INTERP)."""
    try:
        import interpretations
        importlib.reload(interpretations)
        text = interpretations.INTERP.get(tag)
    except ImportError:
        text = None
    return {"type": "markdown", "src": text or f"*(interpretacija: {tag})*"}
