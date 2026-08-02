import { Link } from "react-router-dom";

function Sidebar() {
  return (
    <aside
      style={{
        width: "220px",
        background: "#334155",
        color: "white",
        minHeight: "100vh",
        padding: "20px",
      }}
    >
      <h2>Menu</h2>

      <nav
        style={{
          display: "flex",
          flexDirection: "column",
          gap: "15px",
          marginTop: "20px",
        }}
      >
        <Link to="/">Dashboard</Link>
        <Link to="/product">Product</Link>
        <Link to="/face">Face</Link>
        <Link to="/sentiment">Sentiment</Link>
        <Link to="/chatbot">Chatbot</Link>
      </nav>
    </aside>
  );
}

export default Sidebar;