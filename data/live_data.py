import requests

# Your two API keys
API_KEYS = ["55c31769fb7794f3a332ec1cfa4fa7ba", "b2009ea0733519841db14ed1b077584f"]

def get_lat_lon(city):
    """Convert city name to lat/lon using OpenWeatherMap."""
    for key in API_KEYS:
        try:
            url = f"http://api.openweathermap.org/geo/1.0/direct?q={city}&limit=1&appid={key}"
            response = requests.get(url, timeout=10)
            data = response.json()
            if data:
                return data[0]['lat'], data[0]['lon']
        except:
            continue
    return None, None

def get_pollutants(lat, lon):
    """Fetch live pollutant data from OpenWeatherMap API."""
    for key in API_KEYS:
        try:
            url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={key}"
            response = requests.get(url, timeout=10)
            data = response.json()
            if "list" in data and data["list"]:
                c = data["list"][0]["components"]
                return {
                    "pm2_5": c.get("pm2_5",0),
                    "pm10": c.get("pm10",0),
                    "co": c.get("co",0),
                    "no2": c.get("no2",0),
                    "so2": c.get("so2",0),
                    "o3": c.get("o3",0)
                }
        except:
            continue
    # fallback
    return {"pm2_5":0,"pm10":0,"co":0,"no2":0,"so2":0,"o3":0}
