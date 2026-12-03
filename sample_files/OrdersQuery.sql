SELECT *
FROM Customers c
INNER JOIN Orders o
    ON c.CustomerId = o.CustomerId
WHERE YEAR(o.OrderDate) = 2025
ORDER BY o.OrderDate DESC;
