import { BrowserRouter, Routes, Route } from "react-router-dom";

import Layout from "./components/Layout";

import Dashboard from "./pages/Dashboard";
import Product from "./pages/Product";
import Face from "./pages/Face";
import Sentiment from "./pages/Sentiment";
import Chatbot from "./pages/Chatbot";

function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/product" element={<Product />} />
          <Route path="/face" element={<Face />} />
          <Route path="/sentiment" element={<Sentiment />} />
          <Route path="/chatbot" element={<Chatbot />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;