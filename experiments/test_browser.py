from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True)
    for w in [375,768,1440]:
        page=browser.new_page(viewport={'width':w,'height':850})
        errors=[]
        page.on('pageerror',lambda error: errors.append(str(error)))
        page.goto(Path('website/index.html').resolve().as_uri())
        for policy in ['confidence','gain']:
            page.select_option('#policy',policy)
            for button in page.locator('nav button').all():
                button.click()
                assert page.locator('#count').inner_text().endswith('escalated')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert '380 of' in page.locator('#count').inner_text()
        with page.expect_download() as download: page.click('#save')
        assert len(download.value.path().read_text().splitlines())==17
        assert not errors,errors
        print(w,'passed')
    browser.close()
