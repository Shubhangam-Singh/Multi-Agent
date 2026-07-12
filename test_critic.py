from src.agents.critic import critic_node

# Case A: a deliberately flawed analysis (should be REJECTED)
flawed = {
    "question": "Why did sales drop in March?",
    "plan": ["Compare March sales to February sales"],
    "results": [{
        "step": "Compare March sales to February sales",
        "status": "ok",
        "code": "import pandas as pd\ndf = pd.read_csv('cleaned.csv')\n"
                "feb = df[df.month == 2]['sales'].sum()\n"
                "mar = df[df.month == 3]['sales'].sum()\n"
                "print('february_sales:', feb)\nprint('march_sales:', mar)\n"
                "print('conclusion: sales dropped because March is a bad month')",
        "output": "february_sales: 50000\nmarch_sales: 42000\n"
                  "conclusion: sales dropped because March is a bad month",
    }],
    "retry_count": 0,
}
a = critic_node(flawed)
print("Case A (expect rejected):", a["verdict"])
print("  feedback:", a["critic_feedback"])

# Case B: a sound analysis (should be APPROVED)
sound = {
    "question": "Which region had highest sales?",
    "plan": ["Group sales by region, sort descending"],
    "results": [{
        "step": "Group sales by region",
        "status": "ok",
        "code": "import pandas as pd\ndf = pd.read_csv('cleaned.csv')\n"
                "totals = df.groupby('Region')['Sales'].sum().sort_values(ascending=False)\n"
                "for region, value in totals.items():\n"
                "    print(f'{region}: {value:.0f}')",
        "output": "West: 250127\nEast: 210000\nCentral: 150000\nSouth: 140000",
    }],
    "retry_count": 0,
}
b = critic_node(sound)
print("\nCase B (expect approved):", b["verdict"])
