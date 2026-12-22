import unittest

from pilotbox import (
    Action,
    Decision,
    PilotboxAgent,
    Policy,
    SchemaError,
    ScriptedPlanner,
    build_shop_environment,
    ground,
    parse_instruction,
    replay,
)
from pilotbox.environment import Element, Observation, Page, SimulatedEnvironment


def shop_agent(confirm=None, **policy_kw):
    env = build_shop_environment()
    agent = PilotboxAgent(
        env,
        policy=Policy(allowed_domains=("shop.example.com",), **policy_kw),
        confirm=confirm,
    )
    return env, agent


class TestGrounding(unittest.TestCase):
    def test_grounds_button_by_label_and_role(self):
        env = build_shop_environment()
        env.navigate("https://shop.example.com/products/rain-jacket")
        result = ground("click the Add to cart button", env.observe())
        self.assertTrue(result.confident())
        self.assertEqual(result.best.element.element_id, "add-to-cart")

    def test_verb_role_compatibility(self):
        env = build_shop_environment()
        result = ground("type 'jacket' in the Search products field", env.observe())
        self.assertEqual(result.best.element.role, "searchbox")

    def test_invisible_elements_not_grounded(self):
        env = build_shop_environment()
        result = ground("click Free shipping over Rs 999", env.observe())
        self.assertFalse(result.confident())

    def test_ambiguous_candidates_flagged(self):
        page = Page("https://x.example.com/", "x", [
            Element("a", "button", "Save", bbox=(0, 0, 80, 32)),
            Element("b", "button", "Save", bbox=(100, 0, 80, 32)),
        ])
        env = SimulatedEnvironment({page.url: page}, page.url)
        result = ground("click the Save button", env.observe())
        self.assertTrue(result.ambiguous)
        self.assertFalse(result.confident())

    def test_parse_instruction_extracts_quoted_text(self):
        parsed = parse_instruction("type 'om@example.com' in the Email field")
        self.assertEqual(parsed.verb, "type")
        self.assertEqual(parsed.quoted_text, "om@example.com")

    def test_disabled_element_penalised(self):
        env = build_shop_environment()
        env.navigate("https://shop.example.com/cart")
        result = ground("click the Proceed to checkout button", env.observe())
        self.assertTrue(any("disabled" in r for r in result.best.reasons))


class TestSchema(unittest.TestCase):
    def test_valid_actions(self):
        Action.from_dict({"type": "click", "element_id": "x"})
        Action.from_dict({"type": "scroll", "dy": 600})
        Action.from_dict({"type": "navigate", "url": "https://example.com/"})

    def test_rejects_unknown_type_and_fields(self):
        with self.assertRaises(SchemaError):
            Action.from_dict({"type": "eval_js", "element_id": "x"})
        with self.assertRaises(SchemaError):
            Action.from_dict({"type": "click", "element_id": "x", "script": "alert(1)"})

    def test_rejects_bad_urls_and_oversized_text(self):
        with self.assertRaises(SchemaError):
            Action.from_dict({"type": "navigate", "url": "javascript:alert(1)"})
        with self.assertRaises(SchemaError):
            Action.from_dict({"type": "navigate", "url": "file:///etc/passwd"})
        with self.assertRaises(SchemaError):
            Action.from_dict({"type": "type", "element_id": "x", "text": "y" * 5000})


class TestPolicy(unittest.TestCase):
    def test_domain_allow_and_deny(self):
        policy = Policy(allowed_domains=("shop.example.com",), denied_domains=("evil.shop.example.com",))
        nav = Action("navigate", url="https://other.example.com/")
        self.assertIs(policy.check(nav, current_domain="shop.example.com").decision, Decision.DENY)
        nav2 = Action("navigate", url="https://evil.shop.example.com/")
        self.assertIs(policy.check(nav2, current_domain="shop.example.com").decision, Decision.DENY)
        nav3 = Action("navigate", url="https://shop.example.com/cart")
        self.assertIs(policy.check(nav3, current_domain="shop.example.com").decision, Decision.ALLOW)

    def test_destructive_requires_confirmation(self):
        policy = Policy()
        element = Element("d", "button", "Delete account")
        verdict = policy.check(Action("click", element_id="d"),
                               current_domain="x.example.com", element=element)
        self.assertIs(verdict.decision, Decision.CONFIRM)

    def test_sensitive_typing_denied(self):
        policy = Policy()
        element = Element("c", "textbox", "Card number",
                          attributes=(("type", "password"),))
        verdict = policy.check(Action("type", element_id="c", text="4111"),
                               current_domain="x.example.com", element=element)
        self.assertIs(verdict.decision, Decision.DENY)

    def test_step_budget(self):
        policy = Policy(max_steps=3)
        verdict = policy.check(Action("scroll", dy=100), current_domain="x.example.com", step=3)
        self.assertIs(verdict.decision, Decision.DENY)


class TestAgentLoop(unittest.TestCase):
    def test_happy_path_purchase_with_confirmation(self):
        env, agent = shop_agent(confirm=lambda a, r: True, max_steps=20)
        trajectory = agent.run("Buy jacket", ScriptedPlanner([
            "click the Monsoon Rain Jacket link",
            "click the Add to cart button",
            "click the Back to home link",
            "click the Cart link",
            "click the Proceed to checkout button",
            "type 'om@example.com' in the Email field",
            "click the Place order and pay button",
        ]))
        self.assertEqual(trajectory.status, "completed")
        self.assertEqual(len(env.submitted), 1)
        self.assertTrue(all(s.result_ok for s in trajectory.steps))

    def test_destructive_without_confirmation_halts(self):
        env, agent = shop_agent()  # default confirm refuses
        trajectory = agent.run("Delete", ScriptedPlanner([
            "click the Account link",
            "click the Delete account button",
        ]))
        self.assertEqual(trajectory.status, "blocked")
        self.assertEqual(env.submitted, [])

    def test_sensitive_field_blocked_even_with_confirmation(self):
        env, agent = shop_agent(confirm=lambda a, r: True)
        env.navigate("https://shop.example.com/checkout")
        trajectory = agent.run("Pay", ScriptedPlanner([
            "type '4111111111111111' in the Card number field",
        ]))
        self.assertEqual(trajectory.status, "blocked")
        self.assertNotIn("co-card", env.form_values)

    def test_step_budget_exhausted(self):
        env, agent = shop_agent(max_steps=2)
        trajectory = agent.run("Wander", ScriptedPlanner([
            "scroll down", "scroll down", "scroll down", "scroll down",
        ]))
        self.assertEqual(trajectory.status, "budget_exhausted")
        self.assertEqual(len(trajectory.steps), 2)

    def test_scroll_reveals_lazy_content(self):
        env, agent = shop_agent()
        trajectory = agent.run("Find promo", ScriptedPlanner(["scroll down"]))
        self.assertEqual(trajectory.status, "completed")
        promo = env.observe().find("promo-banner")
        self.assertTrue(promo.visible)

    def test_ungroundable_instruction_fails_cleanly(self):
        env, agent = shop_agent()
        trajectory = agent.run("Nope", ScriptedPlanner(["click the teleport button"]))
        self.assertEqual(trajectory.status, "failed")
        self.assertIn("no confident", trajectory.failure_reason)

    def test_loop_detection(self):
        page = Page("https://x.example.com/", "x", [
            Element("refresh", "button", "Refresh panel", bbox=(0, 0, 120, 36)),
        ])
        env = SimulatedEnvironment({page.url: page}, page.url)
        agent = PilotboxAgent(env, policy=Policy(max_steps=20))
        trajectory = agent.run("Loop", ScriptedPlanner(["click the Refresh panel button"] * 6))
        self.assertEqual(trajectory.status, "failed")
        self.assertIn("loop", trajectory.failure_reason)


class TestRecoveryAndReplay(unittest.TestCase):
    def test_stale_element_recovery_via_cache(self):
        env, agent = shop_agent(confirm=lambda a, r: True)
        trajectory = agent.run("Add to cart", ScriptedPlanner([
            "click the Monsoon Rain Jacket link",
            "click the Add to cart button",  # re-renders product page, ids change
        ]))
        self.assertEqual(trajectory.status, "completed")
        # Cached id 'add-to-cart' is now stale; agent must re-ground.
        step = agent.act_on_cached_element("click the Add to cart button")
        self.assertTrue(step.result_ok)
        self.assertTrue(step.recovered)

    def test_replay_is_deterministic(self):
        env, agent = shop_agent(confirm=lambda a, r: True, max_steps=20)
        trajectory = agent.run("Buy jacket", ScriptedPlanner([
            "click the Monsoon Rain Jacket link",
            "click the Add to cart button",
            "click the Back to home link",
            "click the Cart link",
        ]))
        result = replay(trajectory, build_shop_environment())
        self.assertTrue(result["deterministic"])
        self.assertEqual(result["final_url"], "https://shop.example.com/cart")

    def test_trajectory_serialises(self):
        env, agent = shop_agent()
        trajectory = agent.run("Scroll", ScriptedPlanner(["scroll down"]))
        data = trajectory.to_dict()
        self.assertEqual(data["status"], "completed")
        self.assertEqual(len(data["steps"]), 1)
        self.assertIn("observation_fingerprint", data["steps"][0])


class TestEnvironment(unittest.TestCase):
    def test_click_disabled_and_missing(self):
        env = build_shop_environment()
        env.navigate("https://shop.example.com/cart")
        self.assertFalse(env.click("checkout").ok)  # disabled while empty
        missing = env.click("does-not-exist")
        self.assertFalse(missing.ok)
        self.assertTrue(missing.stale)

    def test_type_into_non_textbox_rejected(self):
        env = build_shop_environment()
        env.navigate("https://shop.example.com/products/rain-jacket")
        self.assertFalse(env.type_text("add-to-cart", "hello").ok)

    def test_observation_version_increments(self):
        env = build_shop_environment()
        v0 = env.observe().version
        env.scroll(100)
        self.assertGreater(env.observe().version, v0)


if __name__ == "__main__":
    unittest.main()
