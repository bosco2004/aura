from datetime import datetime
import platform
import socket
import requests


class EnvironmentAwareness:
    def __init__(self):
        pass

    def get_current_time(self):
        """
        Returns the current system time in ISO format.
        """
        return datetime.now().isoformat()

    def get_time_of_day(self):
        """
        Returns the current time of day category.
        """
        hour = datetime.now().hour
        print(f"[DEBUG] Hour detected: {hour}")
        if 5 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 23:
            return "evening"
        else:
            return "night"

    def get_basic_location_info(self):
        """
        Returns basic system hostname and platform data as a stand-in for location awareness.
        (Can later be expanded to include IP geolocation or GPS data.)
        """
        hostname = socket.gethostname()
        system_info = platform.platform()
        return {
            "hostname": hostname,
            "system": system_info
        }

    def get_geo_location(self):
        """
        Returns IP-based geolocation information using ip-api.com.
        """
        try:
            response = requests.get("http://ip-api.com/json/")
            if response.status_code == 200:
                data = response.json()
                return {
                    "city": data.get("city"),
                    "region": data.get("regionName"),
                    "country": data.get("country"),
                    "lat": data.get("lat"),
                    "lon": data.get("lon"),
                    "ip": data.get("query")
                }
            else:
                return {"error": "Failed to retrieve geolocation"}
        except Exception as e:
            return {"error": str(e)}

    def get_environment_snapshot(self):
        """
        Returns a dictionary with time and basic system/location information.
        """
        return {
            "timestamp": self.get_current_time(),
            "location_info": self.get_basic_location_info(),
            "geo_location": self.get_geo_location(),
            "time_of_day": self.get_time_of_day()
        }
