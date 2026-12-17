"""Zamenja označene interpretacijske celice v že izvedenem notebooku (brez ponovnega učenja)."""
import re, nbformat, interpretations
nb = nbformat.read("Seminarska_naloga.ipynb", 4)
for c in nb.cells:
    m = re.fullmatch(r"\*\(interpretacija: (\w+)\)\*", c.source.strip())
    if m and m.group(1) in interpretations.INTERP:
        c.source = interpretations.INTERP[m.group(1)]
nbformat.write(nb, "Seminarska_naloga.ipynb")
print("patched; preostale oznake:", sum(1 for c in nb.cells if "(interpretacija:" in c.source))
