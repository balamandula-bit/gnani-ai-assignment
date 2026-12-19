from pathlib import Path
from server import HTML
site=Path('public')
site.mkdir(exist_ok=True)
assert b'/*DATA*/' not in HTML and b'<b>951</b>' in HTML
(site/'index.html').write_bytes(HTML)
