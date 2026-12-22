export default function BrandMark({ size = 24 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <rect x="2" y="2" width="24" height="24" rx="4" stroke="#3a3a3e" strokeWidth="1.5" fill="#131217" />
      <path d="M7 10V7H10M18 7H21V10M21 18V21H18M10 21H7V18" stroke="#ffffff" strokeWidth="1.6" strokeLinecap="square" />
      <rect x="11" y="11" width="6" height="6" fill="#4a8ad6" />
      <rect x="14" y="11" width="3" height="3" fill="#e5566f" />
    </svg>
  );
}
