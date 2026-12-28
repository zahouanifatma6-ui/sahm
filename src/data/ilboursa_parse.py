# Parsing helpers for ilboursa article pages (based on the real HTML structure).
import re

def extract_body(soup):
    """Return only the article text: the div 'inarticle', without share box or 'Publié le' line."""
    box = soup.select_one("div.inarticle")
    if box is None:
        return ""
    for tag in box.select(".share_art, .share_mini, .share_source, script, style"):
        tag.decompose()                      # remove share buttons / scripts
    lines = [l.strip() for l in box.get_text("\n").split("\n")]
    lines = [l for l in lines if l and not l.startswith("Publié le")]
    return "\n".join(lines)

def extract_ticker(soup):
    """Ticker only from company-page links /marches/societe/TJL (news_valeur?s=PX1 is not a company)."""
    for a in soup.find_all("a", href=True):
        m = re.search(r"/marches/societe/([A-Za-z0-9]+)", a["href"])
        if m:
            return m.group(1).upper()
    return ""
