import requests
from bs4 import BeautifulSoup
import time
import csv #to save to csv

class SimpleScraper:
   # Web scraper class

    #constructor
    def __init__(self, delay = 2):
        self.delay =  delay #wait between requests
        self.headers = {
            'User-Agent': 'Mozilla/5.0' #pretend browser
        }
        print(f"Scraper created with {delay} second delay")
        pass

    def fetch_page(self, url):
        """
        Fetches a webpage and returns a BS object
        """
        print(f"Fetching: {url}")

        try:
            #delay as to not spam the webpage with requests
            time.sleep(self.delay)

            #make the http request
            response = requests.get(url, headers=self.headers)

            #check if successful (status code 200 = good)
            response.raise_for_status()

            # Parse the html with BS
            soup = BeautifulSoup(response.content, 'html.parser')

            print("Page fetched successfully")
            return soup

        except requests.exceptions.RequestExcetion as e:
            print(f"Error: {e}")
            return None

        pass

    def find_elements(self, url, selector):
        """
        Finda all elements matching a CSS selector 
        Returns list of elements or empty list
        """
        soup = self.fetch_page(url)

        if soup is None:
            return[]
        
        # find all elements matching the selector
        elements = soup.select(selector)

        print(f"Found {len(elements)} elements matching '{selector}'")

        return elements
    
    def scrape_gol_gg_teams(self, url):
   
        """
        Scrapes team statistics from gol.gg
        Returns: list of dictionaries with team data
        """
        soup = self.fetch_page(url)
        
        if soup is None:
            return []
        
        # Find all tables and get table 3 (team stats table)
        tables = soup.find_all('table')
        if len(tables) < 4:
            print("Could not find team stats table")
            return []
        
        team_table = tables[3]
        rows = team_table.find_all('tr')
        
        # Get headers from first row
        header_row = rows[0]
        headers = [th.get_text().strip() for th in header_row.find_all('th')]
        
        print(f"Extracting data for {len(rows)-1} teams...")
        
        teams_data = []
        
        # Skip header row, process all team rows
        for row in rows[1:]:
            cells = row.find_all('td')
            
            # Create dictionary with header:value pairs
            team_dict = {}
            for i, cell in enumerate(cells):
                if i < len(headers):
                    team_dict[headers[i]] = cell.get_text().strip()
            
            teams_data.append(team_dict)
        
        return teams_data

# Test the scraper
scraper = SimpleScraper()
teams = scraper.scrape_gol_gg_teams("https://gol.gg/teams/list/season-S15/split-Summer/tournament-ALL/")

print(f"\nScraped {len(teams)} teams!")

# Show first team as example
if teams:
    print("\n--- First Team Example ---")
    first_team = teams[0]
    for key, value in first_team.items():
        print(f"{key}: {value}")

if teams:
    #create CSV file
    filename = "gol_gg_teams_data.csv"

    with open(filename, 'w', newline ='', encoding = 'utf-8') as f:
        # get column names from first team
        headers = teams[0].keys()
        writer = csv.DictWriter(f, fieldnames=headers)
        # write headers
        writer.writeheader()
        #write all teams
        writer.writerows(teams)


"""
# Test to find match list table
scraper = SimpleScraper()
soup = scraper.fetch_page("https://gol.gg/tournament/tournament-matchlist/LPL%202025%20Split%201/")

if soup:
    # Find all tables
    tables = soup.find_all('table')
    print(f"Found {len(tables)} tables\n")

    # look at each table to find match list
    for i, table in enumerate(tables):
        rows = table.find_all('tr')
        print(f"--- Table {i} ---")
        print(f"Has {len(rows)} rows")

        #print first row to idenity the table
        if len(rows) > 0:
            first_row = rows[0].get_text().strip()[:150] #first 150 chars
            print(f"First row: {first_row}\n")
       
"""

