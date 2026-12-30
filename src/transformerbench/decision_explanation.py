def trace(action,reason,net,cost):
    return dict(action=action,reason=reason,expected_accuracy_change=net,estimated_ms=cost)
