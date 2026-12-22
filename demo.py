"""Pilotbox demo: simulated shop environment. No real browser is driven."""
from pilotbox import PilotboxAgent, Policy, ScriptedPlanner, build_shop_environment, replay


def main() -> None:
    print("Pilotbox - computer-use agent core (simulated page environment)\n")

    print("== Happy path: buy a rain jacket, confirmation granted for payment ==")
    env = build_shop_environment()
    agent = PilotboxAgent(env, policy=Policy(allowed_domains=("shop.example.com",), max_steps=20),
                          confirm=lambda a, r: True)
    trajectory = agent.run("Buy the monsoon rain jacket", ScriptedPlanner([
        "click the Monsoon Rain Jacket link",
        "click the Add to cart button",
        "click the Back to home link",
        "click the Cart link",
        "click the Proceed to checkout button",
        "type 'om@example.com' in the Email field",
        "click the Place order and pay button",
    ]))
    for line in trajectory.summary_lines():
        print(" ", line)
    print("  submitted (simulated):", env.submitted)

    print("\n== Policy: destructive action without confirmation is halted ==")
    env2 = build_shop_environment()
    agent2 = PilotboxAgent(env2, policy=Policy(allowed_domains=("shop.example.com",)))
    t2 = agent2.run("Delete the account", ScriptedPlanner([
        "click the Account link",
        "click the Delete account button",
    ]))
    for line in t2.summary_lines():
        print(" ", line)

    print("\n== Policy: typing into a card field is denied outright ==")
    env3 = build_shop_environment()
    env3.navigate("https://shop.example.com/checkout")
    agent3 = PilotboxAgent(env3, policy=Policy(allowed_domains=("shop.example.com",)),
                           confirm=lambda a, r: True)
    t3 = agent3.run("Pay by card", ScriptedPlanner(["type '4111111111111111' in the Card number field"]))
    for line in t3.summary_lines():
        print(" ", line)

    print("\n== Trajectory replay against a fresh environment ==")
    fresh = build_shop_environment()
    print(" ", replay(trajectory, fresh))


if __name__ == "__main__":
    main()
