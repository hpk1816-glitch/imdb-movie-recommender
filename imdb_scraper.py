"""
IMDb 2024 Movie Scraper
Scrapes movie names and storylines from IMDb using Selenium.
"""

import time
import csv
import logging
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

IMDB_URL = (
    "https://www.imdb.com/search/title/"
    "?title_type=feature&release_date=2024-01-01,2024-12-31"
    "&sort=num_votes,desc&count=50"
)
OUTPUT_CSV = "imdb_movies_2024.csv"
MAX_MOVIES = 100
MOVIES_PER_PAGE = 50
PAGE_LOAD_WAIT = 15


def get_driver():
    """Return a headless Chrome WebDriver using webdriver-manager."""
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    driver.implicitly_wait(5)
    return driver


def get_storyline_from_detail_page(driver, movie_url):
    """Visit movie detail page and return storyline."""
    try:
        driver.get(movie_url)
        wait = WebDriverWait(driver, PAGE_LOAD_WAIT)
        for testid in ("plot-xl", "plot-l", "plot-xs_to_m"):
            try:
                el = wait.until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, f'[data-testid="{testid}"]'))
                )
                text = el.text.strip()
                if text:
                    return text
            except TimeoutException:
                continue
    except WebDriverException as exc:
        logger.warning("Could not fetch %s: %s", movie_url, exc)
    return ""


def scrape_imdb(max_movies=MAX_MOVIES):
    """Scrape IMDb listing page and collect movie names + storylines."""
    movies = []
    driver = get_driver()

    try:
        start = 1
        while len(movies) < max_movies:
            url = IMDB_URL + f"&start={start}"
            logger.info("Loading page (start=%d) ...", start)
            driver.get(url)

            wait = WebDriverWait(driver, PAGE_LOAD_WAIT)
            try:
                wait.until(EC.presence_of_element_located(
                    (By.CSS_SELECTOR, ".ipc-metadata-list-summary-item")
                ))
            except TimeoutException:
                logger.warning("Timed out at start=%d", start)
                break

            cards = driver.find_elements(By.CSS_SELECTOR, ".ipc-metadata-list-summary-item")
            if not cards:
                logger.info("No cards found – stopping.")
                break

            card_data = []
            for card in cards:
                if len(card_data) >= max_movies - len(movies):
                    break
                try:
                    title_el = card.find_element(By.CSS_SELECTOR, ".ipc-title__text")
                    movie_name = title_el.text.strip()
                    if ". " in movie_name:
                        movie_name = movie_name.split(". ", 1)[1]

                    # Try to grab storyline directly from the card
                    storyline = ""
                    try:
                        plot_els = card.find_elements(By.CSS_SELECTOR, ".ipc-html-content-inner-div")
                        for p in plot_els:
                            text = p.text.strip()
                            if text and len(text) > 20:
                                storyline = text
                                break
                    except Exception:
                        pass

                    # Get the detail URL as fallback
                    detail_url = ""
                    try:
                        link_el = card.find_element(By.CSS_SELECTOR, "a.ipc-title-link-wrapper")
                        detail_url = link_el.get_attribute("href").split("?")[0]
                    except Exception:
                        pass

                    card_data.append((movie_name, storyline, detail_url))
                except NoSuchElementException:
                    continue

            # For cards without a storyline, visit detail pages
            for movie_name, storyline, detail_url in card_data:
                if len(movies) >= max_movies:
                    break
                if not storyline and detail_url:
                    logger.info("[%d] Detail page: %s", len(movies) + 1, movie_name)
                    storyline = get_storyline_from_detail_page(driver, detail_url)
                    time.sleep(1)

                if movie_name and storyline:
                    movies.append({"movie_name": movie_name, "storyline": storyline})
                    logger.info("[%d/%d] ✓ %s", len(movies), max_movies, movie_name)
                else:
                    logger.debug("Skipped: %s", movie_name)

            start += MOVIES_PER_PAGE
            time.sleep(2)

    finally:
        driver.quit()
        logger.info("Finished. Total: %d movies", len(movies))

    return movies


def save_to_csv(movies, filepath=OUTPUT_CSV):
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["movie_name", "storyline"])
        writer.writeheader()
        writer.writerows(movies)
    logger.info("Saved %d records to '%s'", len(movies), filepath)


if __name__ == "__main__":
    logger.info("Starting IMDb 2024 movie scrape ...")
    data = scrape_imdb(max_movies=MAX_MOVIES)
    if data:
        save_to_csv(data)
        print(f"\n✅ Done! Scraped {len(data)} movies → imdb_movies_2024.csv")
        print("Next step: streamlit run app.py")
    else:
        print("\n❌ No data collected. Check your internet connection.")
