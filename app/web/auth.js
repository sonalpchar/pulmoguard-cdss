/* PulmoGuard demo sign-in. A student-project demo: there is no server, the accounts are fixed
   below and the signed-in user is kept only in this browser tab (sessionStorage). */
(function () {
  var KEY = "pg_user", user = null, storageOk = true;
  try { user = JSON.parse(sessionStorage.getItem(KEY) || "null"); } catch (e) { storageOk = false; }
  var page = window.PG_PAGE || "";
  if (page !== "login" && storageOk && !user) {
    var here = location.pathname.split("/").pop() + location.search + location.hash;
    location.replace("index.html?next=" + encodeURIComponent(here));
    return;
  }
  var PG = window.PG = window.PG || {};
  PG.ACCOUNTS = {
    doctor: { pass: "pulmo123", name: "Dr. A. Mehta", role: "Pulmonologist" },
    nurse:  { pass: "pulmo123", name: "R. Iyer", role: "Respiratory nurse" },
    sumit:  { pass: "pulmo123", name: "Sumit Arya", role: "Project admin" }
  };
  PG.user = user || (page === "login" ? null : { id: "guest", name: "Guest", role: "Viewer" });
  PG.initials = function (n) { return n.replace(/^(Dr\.|Dr)\s+/, "").split(/[\s.]+/).filter(Boolean).slice(0, 2).map(function (w) { return w[0].toUpperCase(); }).join(""); };
  PG.signIn = function (id, pass) {
    var a = PG.ACCOUNTS[(id || "").trim().toLowerCase()];
    if (!a || a.pass !== pass) return false;
    var u = { id: id.trim().toLowerCase(), name: a.name, role: a.role, since: Date.now() };
    try { sessionStorage.setItem(KEY, JSON.stringify(u)); } catch (e) {}
    PG.user = u; return true;
  };
  PG.signOut = function () { try { sessionStorage.removeItem(KEY); } catch (e) {} location.href = "index.html?out=1"; };
  PG.safeNext = function (n) { return n && /^[a-z_]+\.html([?#][^:]*)?$/i.test(n) && !/^index\.html/i.test(n) ? n : "dashboard.html"; };
  function fill() {
    if (!PG.user) return;
    document.querySelectorAll("[data-user-name]").forEach(function (e) { e.textContent = PG.user.name; });
    document.querySelectorAll("[data-user-role]").forEach(function (e) { e.textContent = PG.user.role; });
    document.querySelectorAll("[data-user-initials]").forEach(function (e) { e.textContent = PG.initials(PG.user.name); });
    document.querySelectorAll("[data-logout]").forEach(function (e) { e.addEventListener("click", PG.signOut); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fill); else fill();
})();
