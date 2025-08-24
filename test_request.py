import requests
import json

# Example input (same as your JSON test data)
data = {
    "age": 25,
    "continent": "Asia",
    "country": "India",
    "education_level": "Bachelors",
    "hours_per_week": 15,
    "num_logins_last_month": 20,
    "videos_watched_pct": 80,
    "assignments_submitted": 5,
    "discussion_posts": 2,
    "is_working_professional": 1,
    "preferred_device": "Laptop",
    "height_cm": 170,
    "weight_kg": 65,
    "num_siblings": 2,
    "has_pet": 0,
    "favorite_color": "Blue",
    "birth_month": 6
}

response = requests.post(
    "http://127.0.0.1:8000/predict",
    headers={"Content-Type": "application/json"},
    data=json.dumps(data)
)

print(response.json())
