TAXONOMY = {
    "PRP": {
        "objectives": ["distance", "picking_time"],
        "variables": ["item_assignment", "routing", "item_assignment_routing"]
    },
    "OBRP": {
        "objectives": ["distance", "picking_time"],
        "variables": ["item_assignment", "batching", "routing", "batching_routing"]
    },
    "OBRSP": {
        "objectives": ["distance", "makespan", "tardiness", "picking_time", "completion_time"],
        "variables": ["item_assignment", "batching", "scheduling", "routing", "batching_routing"]
    }
}
