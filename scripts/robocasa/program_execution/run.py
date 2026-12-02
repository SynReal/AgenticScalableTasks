import json
def supported(p):
    """Reject other semantics before the first action; never reinterpret a draft."""
    expected = [
        [
            {"op": "open", "fixture": "fridge1"},
            {"op": "opened_by", "fixture": "fridge1", "robot": "robot0"},
        ],
        [{"op": "grasped", "robot": "robot1", "object": "apple1"}],
        [
            {"op": "grasped", "robot": "robot1", "object": "apple1"},
            {"op": "outside", "fixture": "fridge1", "object": "apple1"},
        ],
        [
            {"op": "inside", "fixture": "sink1", "object": "apple1"},
            {"op": "released", "robot": "robot1", "object": "apple1"},
        ],
    ]

    def key(preds):
        return sorted(json.dumps(x, sort_keys=True) for x in preds)

    return (
        p["schemaVersion"] == "synreal-task-program/3"
        and [(r["id"], r["model"]) for r in p["robots"]]
        == [("robot0", "PandaOmron"), ("robot1", "PandaOmron")]
        and {f["id"]: (f["type"], f["initialState"]) for f in p["fixtures"]}
        == {"fridge1": ("fridge", "closed"), "sink1": ("sink", "default")}
        and [(o["id"], o["category"], o["startFixture"]) for o in p["objects"]]
        == [("apple1", "apple", "fridge1")]
        and [key(s["all"]) for s in p["stages"]] == [key(s) for s in expected]
        and key(p["final"]) == key(expected[-1])
    )
