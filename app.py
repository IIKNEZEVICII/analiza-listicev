import json
import os
import re
import requests
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup

# --- NASTAVITVE ---
URL = "https://www.avto.net/Ads/results.asp?znamka=&model=&modelID=&tip=&znamka2=&model2=&tip2=&znamka3=&model3=&tip3=&cenaMin=3000&cenaMax=7000&letnikMin=2010&letnikMax=2090&bencin=201&starost2=999&oblika=12,%2013&ccmMin=0&ccmMax=99999&mocMin=&mocMax=&kmMin=0&kmMax=200000&kwMin=0&kwMax=999&motortakt=&motorvalji=&lokacija=0&sirina=&dolzina=&dolzinaMIN=&dolzinaMAX=&nosilnostMIN=&nosilnostMAX=&sedezevMIN=&sedezevMAX=&lezisc=&presek=&premer=&col=&vijakov=&EToznaka=&vozilo=&airbag=&barva=&barvaint=&doseg=&BkType=&BkOkvir=&BkOkvirType=&Bk4=&EQ1=1000000000&EQ2=1000000000&EQ3=1002000000&EQ4=100000000&EQ5=1000000000&EQ6=1000000000&EQ7=1110100020&EQ8=1010000000&EQ9=100000002&EQ10=100000000&EQ11=1000000000&EQ12=102000000&KAT=1010000000&PIA=&PIAzero=&PIAOut=&PSLO=&akcija=&paketgarancije=0&broker=&prikazkategorije=&kategorija=&ONLvid=&ONLnak=&zaloga=10&arhiv=&presort=&tipsort=&stran="
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
DATOTEKA_VIDENI = "videni_oglasi.json"
PREPOVEDANE_BESEDE = ["poškodovan", "karamboliran", "okvara", "nevozen", "za dele", "v okvari", "nedelujoč"]


def poslji_telegram(sporocilo):
    api_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    podatki = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": sporocilo,
        "parse_mode": "HTML",
        "disable_web_page_preview": False
    }
    odgovor = requests.post(api_url, data=podatki, timeout=10)
    if odgovor.status_code != 200:
        print(f"Napaka pri pošiljanju na Telegram: {odgovor.text}")


def nalozi_videne():
    if os.path.exists(DATOTEKA_VIDENI):
        with open(DATOTEKA_VIDENI, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def shrani_videne(videni_set):
    with open(DATOTEKA_VIDENI, "w", encoding="utf-8") as f:
        json.dump(list(videni_set), f, indent=2)


def pridobi_oglase(url):
    oglasi = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
        page = context.new_page()

        print("Odpiram avto.net...")
        page.goto(url, wait_until="domcontentloaded")

        try:
            page.wait_for_selector(".GO-Results-Row", timeout=20000)
        except Exception:
            print("Oglasi se niso naložili pravočasno (možna Cloudflare blokada).")
            browser.close()
            return oglasi

        html = page.content()
        browser.close()

    soup = BeautifulSoup(html, "html.parser")
    vrstice = soup.select(".GO-Results-Row")

    for vrstica in vrstice:
        if "TOP PONUDBA" in vrstica.get_text().upper():
            continue

        povezava_tag = vrstica.select_one("a.stretched-link")
        if not povezava_tag or not povezava_tag.get("href"):
            continue

        relativna_povezava = povezava_tag["href"]
        ujemanje_id = re.search(r"id=(\d+)", relativna_povezava)
        if not ujemanje_id:
            continue
        oglas_id = ujemanje_id.group(1)

        polna_povezava = "https://www.avto.net" + relativna_povezava.replace("..", "")

        naslov_tag = vrstica.select_one(".GO-Results-Naziv")
        naslov = naslov_tag.get_text(strip=True) if naslov_tag else "Neznan naslov"

        cena_tag = vrstica.select_one(
            ".GO-Results-Price-TXT-Regular, "
            ".GO-Results-Price-TXT-AkcijaCena, "
            ".GO-Results-Top-Price-TXT-Regular, "
            ".GO-Results-Top-Price-TXT-AkcijaCena, "
            ".GO-Results-Price-Mid"
        )
        if cena_tag:
            cena = cena_tag.get_text(strip=True)
        else:
            ujemanje_cene = re.search(r"[\d\.]+\s*€", vrstica.get_text())
            cena = ujemanje_cene.group(0) if ujemanje_cene else "Cena ni navedena"

        oglasi.append({
            "id": oglas_id,
            "naslov": naslov,
            "cena": cena,
            "povezava": polna_povezava
        })

    return oglasi


def preveri_nove_oglase():
    prvi_zagon = not os.path.exists(DATOTEKA_VIDENI)
    videni = nalozi_videne()
    oglasi = pridobi_oglase(URL)

    if not oglasi:
        print("Ni najdenih oglasov.")
        return

    novi_oglasi = [o for o in oglasi if o["id"] not in videni]

    if prvi_zagon:
        print(f"Prvi zagon: shranjujem {len(oglasi)} obstoječih oglasov.")
        for o in oglasi:
            videni.add(o["id"])
        shrani_videne(videni)

        testni = oglasi[0]
        sporocilo = (
            f"<b>GitHub Bot uspešno zagnan! (Testni oglas)</b>\n\n"
            f"<b>{testni['naslov']}</b>\n"
            f"Cena: {testni['cena']}\n"
            f"<a href=\"{testni['povezava']}\">Odpri oglas na avto.net</a>"
        )
        poslji_telegram(sporocilo)
    else:
        if not novi_oglasi:
            print("Ni novih oglasov.")
        else:
            print(f"Najdenih novih oglasov: {len(novi_oglasi)}")
            for o in novi_oglasi:
                videni.add(o["id"])

                if any(beseda in o["naslov"].lower() for beseda in PREPOVEDANE_BESEDE):
                    print(f"Preskočen (filter): {o['naslov']}")
                    continue

                sporocilo = (
                    f"<b>Nov oglas na avto.net!</b>\n\n"
                    f"<b>{o['naslov']}</b>\n"
                    f"Cena: {o['cena']}\n"
                    f"<a href=\"{o['povezava']}\">Odpri oglas</a>"
                )
                poslji_telegram(sporocilo)
            shrani_videne(videni)


if __name__ == "__main__":
    preveri_nove_oglase()
