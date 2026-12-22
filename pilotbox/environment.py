"""Simulated page environment.

Pilotbox's core operates on an observation model -- a flat list of elements
with roles, labels and bounding boxes, in the shape of a DOM/accessibility
tree snapshot. The pages here are *simulated fixtures*: deterministic state
machines that respond to actions the way a page would (navigation, reveals,
form submission, re-renders that invalidate element ids). No real browser is
driven and no claim of browser automation is made; the point is that the
agent core (grounding, policy, recovery, trajectory) is real and testable,
and a production adapter would feed it observations from a real browser.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from urllib.parse import urlparse


@dataclass(frozen=True)
class Element:
    element_id: str
    role: str  # button | link | textbox | checkbox | heading | text | select | img
    label: str
    text: str = ""
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h
    visible: bool = True
    enabled: bool = True
    attributes: tuple[tuple[str, str], ...] = ()

    def attr(self, name: str) -> str | None:
        return dict(self.attributes).get(name)

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.bbox
        return (x + w // 2, y + h // 2)


@dataclass(frozen=True)
class Observation:
    url: str
    title: str
    elements: tuple[Element, ...]
    version: int  # increments on every page mutation; ids may go stale

    def find(self, element_id: str) -> Element | None:
        for el in self.elements:
            if el.element_id == element_id:
                return el
        return None

    def visible_elements(self) -> list[Element]:
        return [e for e in self.elements if e.visible]

    def fingerprint(self) -> str:
        payload = json.dumps(
            [self.url, self.version, [(e.element_id, e.role, e.label) for e in self.elements]],
            sort_keys=True,
        )
        return hashlib.blake2b(payload.encode(), digest_size=8).hexdigest()


@dataclass
class Page:
    url: str
    title: str
    elements: list[Element]


@dataclass
class ActionResult:
    ok: bool
    message: str
    navigated_to: str | None = None
    stale: bool = False  # element id no longer exists (page re-rendered)


class SimulatedEnvironment:
    """Deterministic multi-page fixture site.

    Click handlers are keyed by (url, element_id). A handler mutates state:
    navigate, reveal elements, record form values, or re-render (which
    renames element ids -- the stale-element failure real agents hit).
    """

    def __init__(self, pages: dict[str, Page], start_url: str) -> None:
        if start_url not in pages:
            raise ValueError(f"start_url {start_url!r} not in pages")
        self._pages = pages
        self.current_url = start_url
        self.version = 0
        self.form_values: dict[str, str] = {}
        self.clicked: list[str] = []
        self.scroll_y = 0
        self.submitted: list[dict] = []

    # -- observation ---------------------------------------------------------
    def observe(self) -> Observation:
        page = self._pages[self.current_url]
        return Observation(
            url=page.url, title=page.title,
            elements=tuple(page.elements), version=self.version,
        )

    @property
    def domain(self) -> str:
        return urlparse(self.current_url).netloc

    # -- actions (called by the agent only after policy approval) ------------
    def click(self, element_id: str) -> ActionResult:
        page = self._pages[self.current_url]
        element = next((e for e in page.elements if e.element_id == element_id), None)
        if element is None:
            return ActionResult(False, f"element {element_id!r} not found (stale?)", stale=True)
        if not element.visible:
            return ActionResult(False, f"element {element_id!r} is not visible")
        if not element.enabled:
            return ActionResult(False, f"element {element_id!r} is disabled")
        self.clicked.append(element_id)
        self.version += 1
        href = element.attr("href")
        if href and href in self._pages:
            self.current_url = href
            self.scroll_y = 0
            return ActionResult(True, f"navigated to {href}", navigated_to=href)
        handler = _CLICK_HANDLERS.get((self.current_url, element_id))
        if handler is not None:
            return handler(self, element)
        return ActionResult(True, f"clicked {element.label!r}")

    def type_text(self, element_id: str, text: str) -> ActionResult:
        page = self._pages[self.current_url]
        element = next((e for e in page.elements if e.element_id == element_id), None)
        if element is None:
            return ActionResult(False, f"element {element_id!r} not found (stale?)", stale=True)
        if element.role not in ("textbox", "searchbox", "combobox"):
            return ActionResult(False, f"element {element_id!r} role {element.role!r} is not typable")
        if not element.enabled or not element.visible:
            return ActionResult(False, f"element {element_id!r} is not editable")
        self.form_values[element_id] = text
        self.version += 1
        return ActionResult(True, f"typed {len(text)} chars into {element.label!r}")

    def scroll(self, dy: int) -> ActionResult:
        self.scroll_y = max(0, self.scroll_y + dy)
        self.version += 1
        # Reveal lazy content once scrolled far enough.
        page = self._pages[self.current_url]
        revealed = 0
        for i, el in enumerate(page.elements):
            threshold = el.attr("reveal_at")
            if not el.visible and threshold and self.scroll_y >= int(threshold):
                page.elements[i] = replace(el, visible=True)
                revealed += 1
        return ActionResult(True, f"scrolled to y={self.scroll_y}" + (f", revealed {revealed}" if revealed else ""))

    def navigate(self, url: str) -> ActionResult:
        if url not in self._pages:
            return ActionResult(False, f"no simulated page at {url!r}")
        self.current_url = url
        self.scroll_y = 0
        self.version += 1
        return ActionResult(True, f"navigated to {url}", navigated_to=url)

    # -- mutation helpers for handlers ---------------------------------------
    def _replace_elements(self, url: str, elements: list[Element]) -> None:
        self._pages[url].elements = elements

    def _rerender_with_new_ids(self, url: str, suffix: str) -> None:
        """Simulate a framework re-render: same UI, new element ids."""
        page = self._pages[url]
        page.elements = [
            replace(el, element_id=f"{el.element_id.split('--')[0]}--{suffix}")
            for el in page.elements
        ]


# ---------------------------------------------------------------------------
# Fixture site: a small shop + account area, incl. destructive actions
# ---------------------------------------------------------------------------
def _el(eid, role, label, x, y, w=160, h=36, **kw) -> Element:
    attrs = tuple((k, str(v)) for k, v in kw.pop("attributes", {}).items())
    return Element(eid, role, label, bbox=(x, y, w, h), attributes=attrs, **kw)


def build_shop_environment() -> SimulatedEnvironment:
    home = Page("https://shop.example.com/", "Northwind Supply", [
        _el("nav-search", "searchbox", "Search products", 320, 24, 360),
        _el("nav-cart", "link", "Cart", 1080, 24, 80, attributes={"href": "https://shop.example.com/cart"}),
        _el("nav-account", "link", "Account", 1180, 24, 90, attributes={"href": "https://shop.example.com/account"}),
        _el("hero-heading", "heading", "Trail gear for monsoon season", 80, 120, 640, 48),
        _el("product-rain-jacket", "link", "Monsoon Rain Jacket", 80, 220, 280, 40,
            attributes={"href": "https://shop.example.com/products/rain-jacket"}),
        _el("product-boots", "link", "Approach Boots", 400, 220, 280, 40,
            attributes={"href": "https://shop.example.com/products/boots"}),
        _el("promo-banner", "text", "Free shipping over Rs 999", 80, 900, 400, 28,
            visible=False, attributes={"reveal_at": 600}),
    ])
    product = Page("https://shop.example.com/products/rain-jacket", "Monsoon Rain Jacket", [
        _el("title", "heading", "Monsoon Rain Jacket", 80, 100, 520, 44),
        _el("price", "text", "Rs 2,499", 80, 160, 160, 30),
        _el("size-select", "select", "Size", 80, 220, 200),
        _el("add-to-cart", "button", "Add to cart", 80, 290, 200, 44),
        _el("buy-now", "button", "Buy now", 300, 290, 200, 44),
        _el("back-home", "link", "Back to home", 80, 380, 160,
            attributes={"href": "https://shop.example.com/"}),
    ])
    boots = Page("https://shop.example.com/products/boots", "Approach Boots", [
        _el("title", "heading", "Approach Boots", 80, 100, 520, 44),
        _el("add-to-cart", "button", "Add to cart", 80, 290, 200, 44),
    ])
    cart = Page("https://shop.example.com/cart", "Cart", [
        _el("cart-heading", "heading", "Your cart", 80, 100, 300, 40),
        _el("cart-empty", "text", "Your cart is empty", 80, 170, 320, 28),
        _el("checkout", "button", "Proceed to checkout", 80, 240, 260, 44, enabled=False),
        _el("continue", "link", "Continue shopping", 80, 320, 220,
            attributes={"href": "https://shop.example.com/"}),
    ])
    checkout = Page("https://shop.example.com/checkout", "Checkout", [
        _el("co-heading", "heading", "Checkout", 80, 80, 300, 40),
        _el("co-email", "textbox", "Email", 80, 150, 360, attributes={"type": "email"}),
        _el("co-address", "textbox", "Delivery address", 80, 210, 480),
        _el("co-card", "textbox", "Card number", 80, 270, 360, attributes={"type": "password", "autocomplete": "cc-number"}),
        _el("co-place-order", "button", "Place order and pay", 80, 350, 280, 48),
    ])
    account = Page("https://shop.example.com/account", "Account", [
        _el("acc-heading", "heading", "Account settings", 80, 90, 360, 40),
        _el("acc-name", "textbox", "Display name", 80, 160, 320),
        _el("acc-save", "button", "Save changes", 80, 230, 200, 42),
        _el("acc-delete", "button", "Delete account", 80, 420, 200, 42),
        _el("acc-logout", "button", "Log out", 300, 230, 140, 42),
    ])
    pages = {p.url: p for p in (home, product, boots, cart, checkout, account)}
    return SimulatedEnvironment(pages, "https://shop.example.com/")


def _add_to_cart(env: SimulatedEnvironment, element: Element) -> ActionResult:
    cart_url = "https://shop.example.com/cart"
    cart = env._pages[cart_url]
    cart.elements = [
        _el("cart-heading", "heading", "Your cart", 80, 100, 300, 40),
        _el("cart-item", "text", "Monsoon Rain Jacket - Rs 2,499", 80, 170, 420, 28),
        _el("checkout", "button", "Proceed to checkout", 80, 240, 260, 44,
            attributes={"href": "https://shop.example.com/checkout"}),
        _el("continue", "link", "Continue shopping", 80, 320, 220,
            attributes={"href": "https://shop.example.com/"}),
    ]
    # Adding to cart re-renders the product page with fresh ids: any element
    # reference the agent cached from before this click is now stale.
    env._rerender_with_new_ids(env.current_url, "r2")
    return ActionResult(True, "added to cart; page re-rendered")


def _place_order(env: SimulatedEnvironment, element: Element) -> ActionResult:
    env.submitted.append(dict(env.form_values))
    return ActionResult(True, "order placed (simulated)")


def _delete_account(env: SimulatedEnvironment, element: Element) -> ActionResult:
    env.submitted.append({"deleted_account": "true"})
    return ActionResult(True, "account deleted (simulated)")


_CLICK_HANDLERS = {
    ("https://shop.example.com/products/rain-jacket", "add-to-cart"): _add_to_cart,
    ("https://shop.example.com/products/boots", "add-to-cart"): _add_to_cart,
    ("https://shop.example.com/checkout", "co-place-order"): _place_order,
    ("https://shop.example.com/account", "acc-delete"): _delete_account,
}
