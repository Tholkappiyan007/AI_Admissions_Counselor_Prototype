import pandas as pd
import json
import requests
import os
import re


#  Load dataset
df = pd.read_csv("201709301651_masters_portal.csv")

#  Student profile
student_profile = {
    "interests": ["computer science", "data", "ai", "software"],
    "languages_spoken": ["english"],
    "budget_eur": 10000,
    "location_pref": ["berlin", "munich", "hamburg"]
}

#  Convert tuition to float
def parse_tuition(x):
    try:
        return float(str(x).replace(",", "").strip())
    except:
        return None

df["tuition_clean"] = df["tution_1_money"].apply(parse_tuition)

#  Matching logic
def match_score(row):
    subject = str(row['program_name']).lower()
    location = str(row['city']).lower()
    lang = str(row['language']).lower()

    interest_match = any(term in subject for term in student_profile["interests"])
    location_match = any(city in location for city in student_profile["location_pref"])
    lang_match = any(l in lang for l in student_profile["languages_spoken"])
    cost_match = (row["tuition_clean"] is not None) and (row["tuition_clean"] <= student_profile["budget_eur"])

    return sum([interest_match, location_match, lang_match, cost_match])

df["match_score"] = df.apply(match_score, axis=1)
filtered_df = df[df["match_score"] >= 3].sort_values(by="match_score", ascending=False)

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "", str(name)).replace(" ", "_").strip()

def generate_swot_with_llama(course_row):
    prompt = f"""
You are an academic counselor AI. Generate a SWOT (Strengths, Weaknesses, Opportunities, Threats) analysis for this master's program:

Program: {course_row.get('program_name')}
University: {course_row.get('university_name')}
City: {course_row.get('city')}
Language: {course_row.get('language')}
Tuition: €{course_row.get('tution_1_money')}

Return ONLY valid JSON in the following format:

{{
  "Strengths": ["..."],
  "Weaknesses": ["..."],
  "Opportunities": ["..."],
  "Threats": ["..."]
}}
""".strip()

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": prompt,
                "format": "json",
                "stream": False
            },
            timeout=60
        )

        if response.status_code != 200:
            return {"error": f"[ HTTP {response.status_code}] {response.text}"}

        result_json = response.json().get("response")

        try:
            swot = json.loads(result_json)
        except json.JSONDecodeError:
            swot = {"error": "LLaMA returned non-JSON data", "raw_response": result_json}

        # Ensure the folder exists
        os.makedirs("swot", exist_ok=True)

        #  Save the SWOT as JSON file
        file_name = sanitize_filename(course_row.get("program_name", "unknown")) + ".json"
        file_path = os.path.join("swot", file_name)

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(swot, f, indent=2, ensure_ascii=False)

        return swot

    except requests.exceptions.Timeout:
        return {"error": "[Timeout] LLaMA took too long to respond."}
    except requests.exceptions.RequestException as e:
        return {"error": f"[Request error] {str(e)}"}





#  Show top 3 matched programs and SWOTs
for i, row in filtered_df.head(3).iterrows():
    print(f"\n {row['program_name']} at {row['university_name']} ({row['city']}, {row['country_name']})")
    print("Generating SWOT analysis...\n")
    swot = generate_swot_with_llama(row)
    print(swot)
