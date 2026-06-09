def symptom_analysis(symptoms):
    score = 0

    if symptoms["fever"]:
        score += 2
    if symptoms["cough"]:
        score += 2
    if symptoms["breathlessness"]:
        score += 3
    if symptoms["chest_pain"]:
        score += 3
    if symptoms["fatigue"]:
        score += 1

    if score >= 7:
        return "HIGH RISK"
    elif score >= 4:
        return "MEDIUM RISK"
    else:
        return "LOW RISK"


# 🔽 REAL USER INPUT
def get_input(question):
    ans = input(question + " (yes/no): ").strip().lower()
    return ans == "yes"


if __name__ == "__main__":
    symptoms = {
        "fever": get_input("Do you have fever?"),
        "cough": get_input("Do you have cough?"),
        "breathlessness": get_input("Do you have breathlessness?"),
        "chest_pain": get_input("Do you have chest pain?"),
        "fatigue": get_input("Do you feel fatigue?")
    }

    result = symptom_analysis(symptoms)
    print("\nFinal Risk Level:", result)
