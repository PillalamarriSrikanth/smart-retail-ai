class DashboardService:
    def __init__(self):
        self.name = "dashboard_service"

    def get_metrics(self):
        return {"sales": 0, "visitors": 0, "sentiment": "neutral"}
