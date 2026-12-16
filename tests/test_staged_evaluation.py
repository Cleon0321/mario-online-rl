from src.train import budget_evaluations


def test_screening_cannot_consume_final_seeds():
    config = dict(evaluate_at_budget=True, final_eval_min_steps=1000000,
                  eval_seeds=[10000,10001], final_eval_seeds=[30000,30001])
    plan=budget_evaluations(config,250013)
    assert plan == [('budget_development_000250013',[10000,10001])]
    assert budget_evaluations(config,1000013) == [
        ('budget_development_001000013',[10000,10001]),('final_budget',[30000,30001])]


def test_original_baseline_evaluation_unchanged():
    assert budget_evaluations({'final_eval_seeds':[20000]},1000)==[('final_budget',[20000])]


def test_promotion_uses_success_before_progress_and_rejects_no_gain():
    from scripts.adaptive_actions import select_candidate
    reference=dict(success_rate=0.,mean_max_x=375.,mean_raw_return=200.)
    def score(success,x,ret):
        return dict(success_rate=success,mean_max_x=x,mean_raw_return=ret,episode_count=15)
    assert select_candidate({'flat':score(0,450,300)},reference) is None
    assert select_candidate({'far':score(0,2000,1500),'pass':score(1/15,1500,1200)},reference)=='pass'
    assert select_candidate({'far_negative_reward':score(0,2000,-5)},reference) is None
