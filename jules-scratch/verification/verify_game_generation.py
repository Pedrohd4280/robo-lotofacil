import subprocess
import time
from playwright.sync_api import sync_playwright, Page, expect

def run_verification():
    """
    This script starts the server, verifies the game generation, and then stops the server.
    """
    server_process = None
    try:
        # 1. Start the server as a subprocess
        server_process = subprocess.Popen(
            ['python', 'servidor_web.py'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        time.sleep(5) # Give the server time to start

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()

            # Listen for console events and print them
            page.on("console", lambda msg: print(f"Browser console: {msg.text}"))

            # 2. Arrange: Go to the application's homepage.
            page.goto("http://127.0.0.1:8000")

            # 3. Act: Find the "Gerar Jogos" button and click it.
            generate_button = page.get_by_role("button", name="Gerar Jogos")
            generate_button.click()

            # 4. Assert: Wait for the results to be visible.
            results_container = page.locator(".cartoes-container")
            expect(results_container).to_be_visible(timeout=20000)

            # 5. Screenshot: Capture the final result for visual verification.
            page.screenshot(path="jules-scratch/verification/verification.png")

            browser.close()

    finally:
        if server_process:
            server_process.kill()
            stdout, stderr = server_process.communicate()
            print("--- Server STDOUT ---")
            print(stdout)
            print("--- Server STDERR ---")
            print(stderr)

if __name__ == "__main__":
    run_verification()
