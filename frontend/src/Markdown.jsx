import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const components = {
  // Wide tables scroll inside the bubble instead of breaking the layout
  table: ({ node, ...props }) => (
    <div className="md-table-wrap">
      <table {...props} />
    </div>
  ),
  a: ({ node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
};

// Raw HTML in the text is not rendered (react-markdown default), so this is safe for LLM output
export default function Markdown({ text }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  );
}