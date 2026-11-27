import { HashRouter as Router, Routes, Route } from 'react-router-dom';
import {
  ChakraProvider,
  createSystem,
  defaultConfig,
} from '@chakra-ui/react';
import './App.css';

const system = createSystem(defaultConfig);

function Home() {
  return (
    <div className="home">
      <h1>chatsaver</h1>
      <p>Resumable session wrapper around LLM inference servers (vLLM, llama.cpp, ...)</p>
    </div>
  );
}

function App() {
  return (
    <ChakraProvider value={system}>
      <Router>
        <Routes>
          <Route path="/" element={<Home />} />
        </Routes>
      </Router>
    </ChakraProvider>
  );
}

export default App;
