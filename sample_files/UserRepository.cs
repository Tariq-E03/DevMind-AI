public class UserRepository
{
    private string connectionString =
        "Server=localhost;Database=TestDB;" +
        "User Id=admin;Password=DemoPassword123;";

    public DataTable SearchUser(string username)
    {
        using var connection =
            new SqlConnection(connectionString);

        connection.Open();

        string query =
            "SELECT * FROM Users WHERE Username = '"
            + username + "'";

        using var command =
            new SqlCommand(query, connection);

        using var adapter =
            new SqlDataAdapter(command);

        DataTable result = new DataTable();

        adapter.Fill(result);

        return result;
    }
}
